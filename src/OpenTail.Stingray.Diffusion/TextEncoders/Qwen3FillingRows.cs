using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.TextEncoders;

/// <summary>
/// Filling rows of a prompt on a graphics device. They see the prompt's words and nothing else, not even themselves, so all they need of the others is each
/// layer's keys and values of the words. <see cref="Qwen3HiddenStates"/> works these out on the processor, with the rest of the filling rows, at the same time.
/// Of FLUX.2 Klein's 512 rows most are filling rows. The weights are read a few layers ahead and given back when used, as a prompt needs them once.
/// </summary>
/// <remarks>
/// Everything is summed in full precision, like on the processor. Half precision, as the picture transformers have it, is off by 0.0006 a product; 27 layers made 2% of
/// that, and the picture of FLUX.2 Klein 4B moved 3.3 of 255 away from the one in full precision. This way it is 0.3, and 0.2 without a device (2026-12-31).
/// </remarks>
internal static class Qwen3FillingRows
{
    /// <summary>Layers whose weights wait on the device.</summary>
    private const int Ahead = 3;

    /// <summary>The products work on this many rows at a time, and on fewer in the same time.</summary>
    private const int Tile = 128;

    private sealed record Layer(CoreTensor Q, CoreTensor Out, CoreTensor GateUp, CoreTensor Down, CoreTensor NormQ, CoreTensor Norms, CoreTensor Keys, CoreTensor Values)
    {
        public IEnumerable<CoreTensor> Tensors => [Q, Out, GateUp, Down, NormQ, Norms, Keys, Values];
    }

    /// <summary>How many of the filling rows a device should take: whole tiles, and none where it cannot do the same as the processor or gains nothing.</summary>
    public static int RowsOn(IComputeBackend? device, IWeightLoader file, GatedBlockShape s, int filling, int layers)
    {
        if (filling < Tile || s.HeadDim != 128 || device is not ({ CanUploadBeside: true } and IVisionOpsBackend ops and IImageOpsBackend)) return 0;
        for (int layer = 0; layer < layers; layer++)
        {
            string[] names = [s.Qkv[0], s.Out, s.GateUp[0], s.GateUp[1], s.Down];
            var types = Array.ConvertAll(names, name => StoredType(file, s.Name(layer, name) + ".weight"));
            if (types[2] != types[3] || !Array.TrueForAll(types, type => type is { } stored && ops.ComputesInFull(stored))) return 0;
        }
        return filling / Tile * Tile;
    }

    /// <summary>The type of a matrix that can go to the device as the file has it, else null.</summary>
    private static unsafe DType? StoredType(IWeightLoader file, string name) =>
        file is SafetensorsLoader tensors ? tensors.TryGetMappedPointer(name, out _, out _, out string type) && type == "BF16" ? DType.BFloat16 : null
        : file.TryGetRaw(name, out _, out _, out DType stored, out _, out int width) && QuantizedGpuUpload.IsSupported(stored) && width % 256 == 0 ? stored : null;

    /// <param name="x">The rows' word [rows, hidden]. Not changed.</param>
    /// <param name="rope">From <see cref="GatedBlockShape.Rope"/>, for these rows.</param>
    /// <param name="words">How many words there are, and <paramref name="kept"/> a layer's keys and values of them [words, KeyHeads * HeadDim], normalised and
    /// turned. It is asked on another thread and may wait there.</param>
    /// <param name="after">The layer counts whose states are wanted, ascending, and <paramref name="take"/> gets them: the place in the list and the rows' states.</param>
    public static void Run(IComputeBackend device, IWeightLoader file, GatedBlockShape s, float[] x, (float[] Cos, float[] Sin) rope, int words,
        Func<int, (float[] Keys, float[] Values)> kept, int[] after, Action<int, float[]> take)
    {
        var (ops, images) = ((IVisionOpsBackend)device, (IImageOpsBackend)device);
        int d = s.Hidden, rows = x.Length / d, inner = s.Inner, mlp = s.MlpHidden, count = after[^1];
        CoreTensor Values(float[] values, TensorShape shape) => device.Upload(values, shape, exact: true);
        void Free(IEnumerable<CoreTensor> tensors) { foreach (var tensor in tensors) device.Free(tensor); }

        int[] queries = s.RowsOf(GatedBlockShape.Queries);
        ushort[] picked = [];
        CoreTensor Weight(int layer, string[] names, int rowsEach, int cols, int[]? order = null)
        {
            names = Array.ConvertAll(names, name => s.Name(layer, name) + ".weight");
            if (file is SafetensorsLoader tensors) return QuantizedGpuUpload.UploadBf16Rows(device, tensors, names, rowsEach, cols, order, ref picked);
            if (order is not null) return QuantizedGpuUpload.UploadRows(device, file, names[0], rowsEach, order, cols);
            return names.Length == 1 ? QuantizedGpuUpload.UploadMatrix(device, file, names[0], TensorShape.D2(rowsEach, cols)) : QuantizedGpuUpload.UploadStacked(device, file, names[0], names[1], rowsEach, cols);
        }

        using var room = new SemaphoreSlim(Ahead);
        var layers = new DeviceLayers<Layer>(device, count, layer =>
        {
            room.Wait();
            var (q, o, gateUp, down) = (Weight(layer, [s.Qkv[0]], inner, d, queries), Weight(layer, [s.Out], d, inner), Weight(layer, s.GateUp, mlp, d), Weight(layer, [s.Down], d, mlp));
            var normQ = Values(s.HeadNorm(file, layer, s.NormQ), TensorShape.D1(s.HeadDim));
            var norms = Values(s.Modulation([], file.ReadF32(s.Name(layer, "input_layernorm.weight")), file.ReadF32(s.Name(layer, "post_attention_layernorm.weight"))), TensorShape.D1(6 * d));
            var (keys, values) = kept(layer);
            var all = TensorShape.D2(words, inner);
            return new Layer(q, o, gateUp, down, normQ, norms,
                Values(s.Arranged(keys, GatedBlockShape.Keys, words, 0), all), Values(s.Arranged(values, GatedBlockShape.Values, words, 0), all));
        }, layer => Free(layer.Tensors));

        CoreTensor Buffer(int size) => device.Allocate(TensorShape.D2(rows, size));
        CoreTensor hidden = Values(x, TensorShape.D2(rows, d)), cos = Values(rope.Cos, TensorShape.D2(rows, s.HeadDim / 2)), sin = Values(rope.Sin, TensorShape.D2(rows, s.HeadDim / 2)),
            normed = Buffer(d), q = Buffer(inner), attention = Buffer(inner), gateUp = Buffer(2 * mlp), gated = Buffer(mlp), result = Buffer(d);
        try
        {
            for (int layer = 0, next = 0; layer < count; layer++)
            {
                var w = layers[layer];
                images.BeginBatch();
                ops.AdaLNModulate(normed, hidden, w.Norms, rows, d, 0, d, isRmsNorm: true, s.Eps);
                ops.SgemmFull(q, normed, w.Q, rows, d, inner);
                ops.HeadNormRope(q, w.NormQ, cos, sin, rows, s.Heads, s.HeadDim, s.Eps);
                ops.AttentionFull(attention, q, w.Keys, w.Values, rows, words, s.Heads);
                ops.SgemmFull(result, attention, w.Out, rows, inner, d);
                ops.ScaleGateAdd(hidden, result, w.Norms, rows, d, 2 * d);
                ops.AdaLNModulate(normed, hidden, w.Norms, rows, d, 3 * d, 4 * d, isRmsNorm: true, s.Eps);
                ops.SgemmFull(gateUp, normed, w.GateUp, rows, d, 2 * mlp);
                ops.SiluGateMul(gated, gateUp, rows, mlp);
                ops.SgemmFull(result, gated, w.Down, rows, mlp, d);
                ops.ScaleGateAdd(hidden, result, w.Norms, rows, d, 5 * d);
                images.EndBatch();
                layers.Release(layer);
                room.Release();
                if (after[next] != layer + 1) continue;
                var states = new float[rows * d];
                device.Download(hidden, states);
                take(next++, states);
            }
        }
        finally
        {
            room.Release(count);   // for a thread that waits, when something went wrong here
            layers.Dispose();
            Free([hidden, cos, sin, normed, q, attention, gateUp, gated, result]);
        }
    }
}
