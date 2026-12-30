using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage21;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Krea2;

/// <summary>
/// The blocks of <see cref="Krea2Model"/> on a graphics device: text and picture tokens go up once in a step and come back after the
/// last block. The working buffers belong to one number of tokens and one picture shape, and are made anew when those change.
/// </summary>
internal sealed class Krea2GpuBlocks : IDisposable
{
    /// <summary>One block's weights. The MLP's gate and up matrices are one, as their results are multiplied together.</summary>
    private sealed record BlockWeights(CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Gate, CoreTensor Out, CoreTensor GateUp, CoreTensor Down,
        CoreTensor NormQ, CoreTensor NormK, float[] PreNorm, float[] PostNorm, BlockAddOns? AddOns)
    {
        public CoreTensor[] Tensors => [Q, K, V, Gate, Out, GateUp, Down, NormQ, NormK, .. AddOns?.Tensors ?? []];
    }

    /// <summary>What add-ons (LoRA) add to a block's products, where they change it.</summary>
    private sealed record BlockAddOns(DeviceLowRank? Q, DeviceLowRank? K, DeviceLowRank? V, DeviceLowRank? Gate, DeviceLowRank? Out, DeviceLowRank? GateUp, DeviceLowRank? Down)
    {
        public IEnumerable<CoreTensor> Tensors => DeviceLowRank.Tensors(Q, K, V, Gate, Out, GateUp, Down);
    }

    /// <summary>Working buffers for add-ons: the thin product, a change of each width, and the gated values that the last product reads.</summary>
    private sealed record AddOnBuffers(CoreTensor Low, CoreTensor Hidden, CoreTensor Narrow, CoreTensor GateUp, CoreTensor Gated)
    {
        public CoreTensor[] Tensors => [Low, Hidden, Narrow, GateUp, Gated];
    }

    private sealed record Buffers(int Text, int Height, int Width, CoreTensor Cos, CoreTensor Sin, CoreTensor Normed, CoreTensor Q, CoreTensor K, CoreTensor V,
        CoreTensor NarrowK, CoreTensor NarrowV, CoreTensor Attention, CoreTensor Gate, CoreTensor GateUp, CoreTensor Out, AddOnBuffers? AddOns)
    {
        public CoreTensor[] Tensors => [Cos, Sin, Normed, Q, K, V, NarrowK, NarrowV, Attention, Gate, GateUp, Out, .. AddOns?.Tensors ?? []];
    }

    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly Krea2Params _p;
    private readonly LowRankPairs? _addOns;
    private readonly DeviceLayers<BlockWeights> _blocks;
    private Buffers? _buffers;

    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, Krea2Params p)
    {
        int d = p.HiddenSize, kv = p.NumKvHeads * p.HeadDim, mlp = p.MlpHidden;
        return QuantizedGpuUpload.BlocksFitOn(device, weights, Enumerable.Range(0, p.NumLayers).SelectMany(layer => new[]
        {
            ("attn.wq", d, d), ("attn.wk", kv, d), ("attn.wv", kv, d), ("attn.gate", d, d), ("attn.wo", d, d), ("mlp.gate", mlp, d), ("mlp.up", mlp, d), ("mlp.down", d, mlp),
        }.Select(m => ($"blocks.{layer}.{m.Item1}.weight", m.Item2, m.Item3))));
    }

    public Krea2GpuBlocks(IComputeBackend device, IWeightLoader file, Krea2Params p, LowRankPairs? addOns = null)
    {
        (_ops, _images, _p, _addOns) = ((IVisionOpsBackend)device, (IImageOpsBackend)device, p, addOns);
        int d = p.HiddenSize, kv = p.NumKvHeads * p.HeadDim;
        // Norm weights are stored as scale - 1.
        float[] Scale(string name) => Array.ConvertAll(file.ReadF32(name), v => v + 1f);
        _blocks = new DeviceLayers<BlockWeights>(device, p.NumLayers, layer =>
        {
            string b = $"blocks.{layer}.";
            CoreTensor Matrix(string name, int rows, int cols) => QuantizedGpuUpload.UploadMatrix(device, file, b + name + ".weight", TensorShape.D2(rows, cols));
            CoreTensor HeadScale(string name) => device.Upload(Scale(b + name), TensorShape.D1(p.HeadDim), exact: true);
            DeviceLowRank? Change(string name) => DeviceLowRank.Upload(device, addOns!.Read(b + name));
            var changes = addOns is null ? null : new BlockAddOns(Change("attn.wq"), Change("attn.wk"), Change("attn.wv"), Change("attn.gate"), Change("attn.wo"),
                DeviceLowRank.Upload(device, addOns.ReadStacked(b + "mlp.gate", b + "mlp.up", p.MlpHidden)), Change("mlp.down"));
            return new BlockWeights(Matrix("attn.wq", d, d), Matrix("attn.wk", kv, d), Matrix("attn.wv", kv, d), Matrix("attn.gate", d, d), Matrix("attn.wo", d, d),
                QuantizedGpuUpload.UploadStacked(device, file, b + "mlp.gate.weight", b + "mlp.up.weight", p.MlpHidden, d), Matrix("mlp.down", d, p.MlpHidden),
                HeadScale("attn.qknorm.qnorm.scale"), HeadScale("attn.qknorm.knorm.scale"), Scale(b + "prenorm.scale"), Scale(b + "postnorm.scale"), changes);
        }, block => Free(block.Tensors));
    }

    /// <summary>All tokens [text + picture, hidden] through all blocks, in place.</summary>
    /// <param name="modulation">A block's scale, shift, gate, scale, shift, gate at this time.</param>
    public void Run(float[] x, int text, int height, int width, Func<int, float[]> modulation)
    {
        int d = _p.HiddenSize, rows = x.Length / d, heads = _p.NumHeads, kvHeads = _p.NumKvHeads, headDim = _p.HeadDim, kv = kvHeads * headDim, mlp = _p.MlpHidden;
        var b = BuffersFor(text, height, width);
        const int scale1 = 0;
        int shift1 = d, gate1 = 2 * d, scale2 = 3 * d, shift2 = 4 * d, gate2 = 5 * d;

        using var hidden = _ops.Upload(x, TensorShape.D2(rows, d), exact: true);
        // Vulkan's EndBatch waits for the submitted work. Reuse one host-visible
        // modulation buffer after each wait instead of allocating/uploading per block.
        using var pinnedMod = _ops is Vulkan.VulkanBackend
            ? _ops.AllocatePinned(TensorShape.D1(6 * d)) : null;
        for (int layer = 0; layer < _p.NumLayers; layer++)
        {
            var w = _blocks[layer];
            // The device's operation is norm * (1 + scale) + shift; this model's norms also have a weight of their own.
            float[] values = modulation(layer);
            for (int i = 0; i < d; i++)
            {
                values[scale1 + i] = w.PreNorm[i] * (1f + values[scale1 + i]) - 1f;
                values[scale2 + i] = w.PostNorm[i] * (1f + values[scale2 + i]) - 1f;
            }
            using var uploadedMod = pinnedMod is null ? _ops.Upload(values, TensorShape.D1(values.Length), exact: true) : null;
            if (pinnedMod is not null) _ops.WritePinned(pinnedMod, values);
            var mod = pinnedMod ?? uploadedMod!;

            void Product(CoreTensor output, CoreTensor input, CoreTensor weight, DeviceLowRank? change, int inDim, int outDim)
            {
                _ops.Sgemm(output, input, weight, rows, inDim, outDim);
                if (change is not null) change.AddTo(_ops, output, input, rows, inDim, outDim, b.AddOns!.Low, outDim == d ? b.AddOns.Hidden : outDim == kv ? b.AddOns.Narrow : b.AddOns.GateUp);
            }

            // One submission per block: long enough to keep the device busy, short enough for a desktop that shares it.
            _images.BeginBatch();
            _ops.AdaLNModulate(b.Normed, hidden, mod, rows, d, shift1, scale1, isRmsNorm: true, _p.Eps);
            Product(b.Q, b.Normed, w.Q, w.AddOns?.Q, d, d);
            Product(b.NarrowK, b.Normed, w.K, w.AddOns?.K, d, kv);
            Product(b.NarrowV, b.Normed, w.V, w.AddOns?.V, d, kv);
            Product(b.Gate, b.Normed, w.Gate, w.AddOns?.Gate, d, d);
            _ops.RepeatInterleaveHeads(b.K, b.NarrowK, rows, kvHeads, heads / kvHeads, headDim);
            _ops.RepeatInterleaveHeads(b.V, b.NarrowV, rows, kvHeads, heads / kvHeads, headDim);
            _ops.QKNorm(b.Q, b.K, w.NormQ, w.NormK, rows, heads, headDim, _p.Eps);
            _ops.Flux2DRoPE(b.Q, b.K, b.Cos, b.Sin, 0, rows, heads, headDim);
            _images.MultiHeadAttentionTiled(b.Attention, b.Q, b.K, b.V, rows, rows, heads, headDim);
            _ops.SigmoidMulInPlace(b.Attention, b.Gate);
            Product(b.Out, b.Attention, w.Out, w.AddOns?.Out, d, d);
            _ops.ScaleGateAdd(hidden, b.Out, mod, rows, d, gate1);

            _ops.AdaLNModulate(b.Normed, hidden, mod, rows, d, shift2, scale2, isRmsNorm: true, _p.Eps);
            Product(b.GateUp, b.Normed, w.GateUp, w.AddOns?.GateUp, d, 2 * mlp);
            if (w.AddOns?.Down is { } down)
            {
                _ops.SiluGateMul(b.AddOns!.Gated, b.GateUp, rows, mlp);
                Product(b.Out, b.AddOns.Gated, w.Down, down, mlp, d);
            }
            else
            {
                _ops.SgemmSiluGate(b.Out, b.GateUp, w.Down, rows, mlp, d);
            }
            _ops.ScaleGateAdd(hidden, b.Out, mod, rows, d, gate2);
            _images.EndBatch();
        }
        _ops.Synchronize();
        _ops.Download(hidden, x);
    }

    private Buffers BuffersFor(int text, int height, int width)
    {
        if (_buffers is { } kept && (kept.Text, kept.Height, kept.Width) == (text, height, width)) return kept;
        Free(_buffers?.Tensors);
        int d = _p.HiddenSize, kv = _p.NumKvHeads * _p.HeadDim, rows = text + height * width;
        var (cos, sin) = QwenImage21RoPE.Build(Krea2Model.Positions(text, height, width), _p.AxesDim, _p.RopeTheta);
        CoreTensor Table(float[] values) => _ops.Upload(values, TensorShape.D2(rows, _p.HeadDim / 2), exact: true);
        CoreTensor Buffer(int size) => _ops.Allocate(TensorShape.D2(rows, size));
        return _buffers = new Buffers(text, height, width, Table(cos), Table(sin), Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(kv), Buffer(kv),
            Buffer(d), Buffer(d), Buffer(2 * _p.MlpHidden), Buffer(d),
            _addOns is null ? null : new AddOnBuffers(Buffer(2 * _addOns.MaxRank), Buffer(d), Buffer(kv), Buffer(2 * _p.MlpHidden), Buffer(_p.MlpHidden)));
    }

    private void Free(CoreTensor[]? tensors)
    {
        foreach (var tensor in tensors ?? []) _ops.Free(tensor);
    }

    public void Dispose()
    {
        Free(_buffers?.Tensors);
        _buffers = null;
        _blocks.Dispose();
    }
}
