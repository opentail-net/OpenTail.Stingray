using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// The blocks of <see cref="QwenImage21Model"/> on a graphics device, for one prompt and picture size: the picture tokens go through all
/// of them there, and the prompt's keys and values come from the processor once. Attention does not care about the order of its keys,
/// so the prompt's rows follow the picture's: the device writes the picture's keys and values straight to their place.
/// </summary>
internal sealed class QwenImage21GpuBlocks : IDisposable
{
    /// <summary>One block's weights, as the file stores them where the device can multiply that.</summary>
    internal sealed record BlockWeights(CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Out, CoreTensor GateUp, CoreTensor? Up, CoreTensor Down, CoreTensor NormQ, CoreTensor NormK, BlockAddOns? AddOns)
    {
        public CoreTensor[] All => Up is null ? [Q, K, V, Out, GateUp, Down, NormQ, NormK, .. AddOns?.All ?? []]
            : [Q, K, V, Out, GateUp, Up, Down, NormQ, NormK, .. AddOns?.All ?? []];
    }

    internal sealed record BlockAddOns(DeviceLowRank? Q, DeviceLowRank? K, DeviceLowRank? V, DeviceLowRank? Out,
        DeviceLowRank? GateUp, DeviceLowRank? Up, DeviceLowRank? Down)
    {
        public IEnumerable<CoreTensor> All => DeviceLowRank.Tensors(Q, K, V, Out, GateUp, Up, Down);
    }

    public delegate void KeysAndValues(int layer, ReadOnlySpan<float> keys, ReadOnlySpan<float> values);

    private readonly IVisionOpsBackend _ops;
    private readonly IComputeBackend _device;
    private readonly IImageOpsBackend _images;
    private readonly QwenImage21Params _p;
    private readonly QwenImage21Prompt _prompt;
    private readonly int _height, _width;
    private DeviceLayers<BlockWeights>? _blocks;
    private readonly CoreTensor[] _promptKeys, _promptValues;
    private readonly CoreTensor _cos, _sin, _normed, _q, _k, _v, _attention, _gateUp, _out;
    private readonly CoreTensor? _up;
    private readonly CoreTensor? _low, _changeHidden, _changeGateUp, _changeMlp, _gated;

    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, QwenImage21Params p, LowRankPairs? addOns = null)
    {
        // Reserve an upper bound for all adapter matrices, including split MLP projections.
        long extra = addOns is null ? 0 : 4L * p.NumLayers * addOns.MaxRank * (11L * p.HiddenSize + 3L * p.MlpHidden);
        return QuantizedGpuUpload.BlocksFitOn(device, weights, Enumerable.Range(0, p.NumLayers)
            .SelectMany(layer => Matrices(layer, p, QwenImage21Model.UsesSplitMlp(weights))), extra);
    }

    private static (string Name, int Rows, int Cols)[] Matrices(int layer, QwenImage21Params p, bool split)
    {
        string block = $"transformer_blocks.{layer}.";
        int d = p.HiddenSize;
        return
        [
            (block + "attn.to_q.weight", d, d), (block + "attn.to_k.weight", d, d), (block + "attn.to_v.weight", d, d), (block + "attn.to_out.0.weight", d, d),
            .. split
                ? new[] { (block + "img_mlp.gate_layer.weight", p.MlpHidden, d), (block + "img_mlp.proj.weight", p.MlpHidden, d) }
                : new[] { (block + "img_mlp.gate_up.weight", 2 * p.MlpHidden, d) },
            (block + "img_mlp.out.weight", d, p.MlpHidden),
        ];
    }

    /// <param name="weights">The weights of an earlier picture size, see <see cref="TakeWeights"/>; null uploads them.</param>
    public QwenImage21GpuBlocks(IComputeBackend device, IWeightLoader file, QwenImage21Params p, QwenImage21Prompt prompt, int height, int width,
        (float[] Cos, float[] Sin) rope, DeviceLayers<BlockWeights>? weights, LowRankPairs? addOns = null)
    {
        _device = device;
        (_ops, _images, _p, _prompt, _height, _width) = ((IVisionOpsBackend)device, (IImageOpsBackend)device, p, prompt, height, width);
        int d = p.HiddenSize, rows = height * width, keyRows = rows + prompt.Tokens;
        CoreTensor Upload(float[] values, int width) => device.Upload(values, TensorShape.D2(values.Length / width, width), exact: true);
        _promptKeys = [.. prompt.Keys.Select(k => Upload(k, d))];
        _promptValues = [.. prompt.Values.Select(v => Upload(v, d))];
        (_cos, _sin) = (Upload(rope.Cos, p.HeadDim / 2), Upload(rope.Sin, p.HeadDim / 2));
        CoreTensor Buffer(int n, int width) => device.Allocate(TensorShape.D2(n, width));
        (_normed, _q, _attention, _out) = (Buffer(rows, d), Buffer(rows, d), Buffer(rows, d), Buffer(rows, d));
        bool split = QwenImage21Model.UsesSplitMlp(file);
        (_k, _v, _gateUp) = (Buffer(keyRows, d), Buffer(keyRows, d), Buffer(rows, (split ? 1 : 2) * p.MlpHidden));
        _up = split ? Buffer(rows, p.MlpHidden) : null;
        if (addOns is not null)
            (_low, _changeHidden, _changeGateUp, _changeMlp, _gated) =
                (Buffer(rows, addOns.MaxRank), Buffer(rows, d), Buffer(rows, 2 * p.MlpHidden), Buffer(rows, p.MlpHidden), Buffer(rows, p.MlpHidden));

        // Last: what fails after this would leave its thread reading.
        _blocks = weights ?? new DeviceLayers<BlockWeights>(device, p.NumLayers, layer =>
        {
            var m = Matrices(layer, p, split).Select(x => QuantizedGpuUpload.UploadMatrix(device, file, x.Name, TensorShape.D2(x.Rows, x.Cols))).ToArray();
            CoreTensor Norm(string name) => device.Upload(file.ReadF32($"transformer_blocks.{layer}.attn.{name}.weight"), TensorShape.D1(p.HeadDim), exact: true);
            DeviceLowRank? Change(string name) => DeviceLowRank.Upload(device, addOns!.Read($"transformer_blocks.{layer}." + name));
            var changes = addOns is null ? null : new BlockAddOns(Change("attn.to_q"), Change("attn.to_k"), Change("attn.to_v"),
                Change("attn.to_out.0"), Change(split ? "img_mlp.gate_layer" : "img_mlp.gate_up"),
                split ? Change("img_mlp.proj") : null, Change("img_mlp.out"));
            return new BlockWeights(m[0], m[1], m[2], m[3], m[4], split ? m[5] : null, m[split ? 6 : 5], Norm("norm_q"), Norm("norm_k"), changes);
        }, block => Array.ForEach(block.All, device.Free));
    }

    public bool Fits(QwenImage21Prompt prompt, int height, int width) => ReferenceEquals(prompt, _prompt) && (height, width) == (_height, _width);

    /// <summary>Hands the weights on, so that <see cref="Dispose"/> leaves them.</summary>
    public DeviceLayers<BlockWeights>? TakeWeights()
    {
        var weights = _blocks;
        _blocks = null;
        return weights;
    }

    /// <summary>The picture tokens [tokens, hidden] through all blocks, in place.</summary>
    /// <param name="modulation">(1 + scale), gate, (1 + scale), gate, as the processor uses them.</param>
    /// <param name="keep">Gets each layer's keys and values of these tokens, for a picture that is part of a prompt.</param>
    public void Run(float[] x, float[][] modulation, KeysAndValues? keep = null)
    {
        int d = _p.HiddenSize, rows = _height * _width, keyRows = rows + _prompt.Tokens, mlp = _p.MlpHidden;
        // The device's operation is norm * (1 + scale) + shift; the model has no shift.
        var values = new float[5 * d];
        for (int i = 0; i < 4; i++) modulation[i].CopyTo(values, (i + 1) * d);
        for (int i = 0; i < d; i++) (values[d + i], values[3 * d + i]) = (values[d + i] - 1f, values[3 * d + i] - 1f);
        const int shift = 0;
        int scale1 = d, gate1 = 2 * d, scale2 = 3 * d, gate2 = 4 * d;

        using var mod = _ops.Upload(values, TensorShape.D1(values.Length), exact: true);
        using var hidden = _ops.Upload(x, TensorShape.D2(rows, d), exact: true);
        void Product(CoreTensor output, CoreTensor input, CoreTensor weight, DeviceLowRank? change,
            int inDim, int outDim, CoreTensor? changeBuffer)
        {
            _ops.Sgemm(output, input, weight, rows, inDim, outDim);
            Change(output, input, change, inDim, outDim, changeBuffer);
        }
        void Change(CoreTensor output, CoreTensor input, DeviceLowRank? change, int inDim, int outDim, CoreTensor? changeBuffer)
        {
            if (change is not null) change.AddTo(_device, output, input, rows, inDim, outDim, _low!, changeBuffer!);
        }
        long promptAt = (long)rows * d * sizeof(float), promptBytes = (long)_prompt.Tokens * d * sizeof(float);
        for (int layer = 0; layer < _p.NumLayers; layer++)
        {
            var w = _blocks![layer];
            // One submission per block: long enough to keep the device busy, short enough for a desktop that shares it.
            _images.BeginBatch();
            _ops.AdaLNModulate(_normed, hidden, mod, rows, d, shift, scale1, isRmsNorm: false, _p.Eps);
            _ops.SgemmEach(_normed, rows, d, [(_q, w.Q, d), (_k, w.K, d), (_v, w.V, d)]);
            Change(_q, _normed, w.AddOns?.Q, d, d, _changeHidden);
            Change(_k, _normed, w.AddOns?.K, d, d, _changeHidden);
            Change(_v, _normed, w.AddOns?.V, d, d, _changeHidden);
            _ops.QKNorm(_q, _k, w.NormQ, w.NormK, rows, _p.NumHeads, _p.HeadDim, _p.Eps);
            _ops.Flux2DRoPE(_q, _k, _cos, _sin, 0, rows, _p.NumHeads, _p.HeadDim);
            _ops.RecordComputeCopyRegion(_k, promptAt, _promptKeys[layer], 0, promptBytes);
            _ops.RecordComputeCopyRegion(_v, promptAt, _promptValues[layer], 0, promptBytes);
            _images.MultiHeadAttentionTiled(_attention, _q, _k, _v, rows, keyRows, _p.NumHeads, _p.HeadDim);
            Product(_out, _attention, w.Out, w.AddOns?.Out, d, d, _changeHidden);
            _ops.ScaleGateAdd(hidden, _out, mod, rows, d, gate1);

            _ops.AdaLNModulate(_normed, hidden, mod, rows, d, shift, scale2, isRmsNorm: false, _p.Eps);
            if (w.Up is { } up && _up is { } upBuffer)
            {
                Product(_gateUp, _normed, w.GateUp, w.AddOns?.GateUp, d, mlp, _changeMlp);
                Product(upBuffer, _normed, up, w.AddOns?.Up, d, mlp, _changeMlp);
                _ops.SiLuMul(_gateUp, upBuffer);
                Product(_out, _gateUp, w.Down, w.AddOns?.Down, mlp, d, _changeHidden);
            }
            else
            {
                Product(_gateUp, _normed, w.GateUp, w.AddOns?.GateUp, d, 2 * mlp, _changeGateUp);
                if (w.AddOns?.Down is { } down)
                {
                    _ops.SiluGateMul(_gated!, _gateUp, rows, mlp);
                    Product(_out, _gated!, w.Down, down, mlp, d, _changeHidden);
                }
                else _ops.SgemmSiluGate(_out, _gateUp, w.Down, rows, mlp, d);
            }
            _ops.ScaleGateAdd(hidden, _out, mod, rows, d, gate2);
            _images.EndBatch();
            if (keep is null) continue;
            _ops.Synchronize();
            var (k, v) = (new float[rows * d], new float[rows * d]);
            _ops.Download(_k, k);
            _ops.Download(_v, v);
            keep(layer, k, v);
        }
        _ops.Synchronize();
        _ops.Download(hidden, x);
    }

    public void Dispose()
    {
        _blocks?.Dispose();
        _blocks = null;
        foreach (var tensor in _promptKeys.Concat(_promptValues).Concat([_cos, _sin, _normed, _q, _k, _v, _attention, _gateUp, _out]))
            _ops.Free(tensor);
        if (_up is not null) _ops.Free(_up);
        foreach (var tensor in new[] { _low, _changeHidden, _changeGateUp, _changeMlp, _gated })
            if (tensor is not null) _ops.Free(tensor);
    }
}
