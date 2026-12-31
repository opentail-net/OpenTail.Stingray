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
        public CoreTensor[] Tensors => [Cos, Sin, Normed, Q, .. (ReferenceEquals(K, NarrowK) ? new[] { K, V } : new[] { K, V, NarrowK, NarrowV }), Attention, Gate, GateUp, Out, .. AddOns?.Tensors ?? []];
    }

    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly Krea2Params _p;
    private readonly LowRankPairs? _addOns;
    private readonly DeviceLayers<BlockWeights> _blocks;
    private Buffers? _buffers;

    /// <summary>Conservative working-buffer estimate for the actual token geometry (not weight storage).</summary>
    internal static long WorkingBytes(Krea2Params p, int rows, bool joint)
    {
        long d = p.HiddenSize, kv = (long)p.NumKvHeads * p.HeadDim;
        // Hidden, normalized input, Q, gate, attention, output, MLP gate/up, narrow KV,
        // optional expanded KV, rotary tables and allowance for GEMM/attention scratch.
        long floatsPerRow = 7 * d + 2L * p.MlpHidden + 2 * kv + (joint ? 0 : 2 * d) + p.HeadDim;
        return checked(rows * floatsPerRow * sizeof(float));
    }

    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, Krea2Params p, int rows)
    {
        int d = p.HiddenSize, kv = p.NumKvHeads * p.HeadDim, mlp = p.MlpHidden;
        bool joint = device is IImageOpsBackend images && images.SupportsJointGqa(p.NumHeads, p.NumKvHeads, p.HeadDim);
        // BlocksFitOn already reserves 2 GB. Add only the excess so small images
        // keep their existing admission behaviour.
        long extra = Math.Max(0, WorkingBytes(p, rows, joint) - 2_000_000_000);
        return QuantizedGpuUpload.BlocksFitOn(device, weights, Enumerable.Range(0, p.NumLayers).SelectMany(layer => new[]
        {
            ("attn.wq", d, d), ("attn.wk", kv, d), ("attn.wv", kv, d), ("attn.gate", d, d), ("attn.wo", d, d), ("mlp.gate", mlp, d), ("mlp.up", mlp, d), ("mlp.down", d, mlp),
        }.Select(m => ($"blocks.{layer}.{m.Item1}.weight", m.Item2, m.Item3))), extra);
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
                QuantizedGpuUpload.UploadStacked(device, file, b + "mlp.gate.weight", b + "mlp.up.weight", p.MlpHidden, d),
                Matrix("mlp.down", d, p.MlpHidden),
                HeadScale("attn.qknorm.qnorm.scale"), HeadScale("attn.qknorm.knorm.scale"), Scale(b + "prenorm.scale"), Scale(b + "postnorm.scale"), changes);
        }, block => Free(block.Tensors));
    }

    /// <summary>All tokens [text + picture, hidden] through all blocks, in place.</summary>
    /// <param name="modulation">A block's scale, shift, gate, scale, shift, gate at this time.</param>
    public void Run(float[] x, int text, int height, int width, Action<int, float[]> modulation)
    {
        int d = _p.HiddenSize, rows = x.Length / d, heads = _p.NumHeads, kvHeads = _p.NumKvHeads, headDim = _p.HeadDim, kv = kvHeads * headDim, mlp = _p.MlpHidden;
        var b = BuffersFor(text, height, width);
        const int scale1 = 0;
        // A block ends with adding its feed-forward's result. The next block does that, in one step with its own first norm, so it also takes that gate.
        int shift1 = d, gate1 = 2 * d, scale2 = 3 * d, shift2 = 4 * d, gate2 = 5 * d, gateBefore = 6 * d;

        using var hidden = _ops.Upload(x, TensorShape.D2(rows, d), exact: true);
        // Vulkan can submit several blocks together. Each in-flight block needs
        // its own modulation buffer; reuse those only after EndBatch has waited.
        int batch = _ops is Vulkan.VulkanBackend && int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_KREA2_BATCH"), out int requested)
            ? Math.Clamp(requested, 1, 4) : 1;
        CoreTensor[] pinned = _ops is Vulkan.VulkanBackend
            ? Enumerable.Range(0, batch).Select(_ => _ops.AllocatePinned(TensorShape.D1(7 * d))).ToArray() : [];
        var values = new float[7 * d];
        try
        {
            for (int first = 0; first < _p.NumLayers; first += batch)
            {
                int end = Math.Min(first + batch, _p.NumLayers);
                void Fill(int layer)
                {
                    var weight = _blocks[layer];
                    values.AsSpan(gate2, d).CopyTo(values.AsSpan(gateBefore));
                    modulation(layer, values);
                    for (int i = 0; i < d; i++)
                    {
                        values[scale1 + i] = weight.PreNorm[i] * (1f + values[scale1 + i]) - 1f;
                        values[scale2 + i] = weight.PostNorm[i] * (1f + values[scale2 + i]) - 1f;
                    }
                }
                for (int layer = first; pinned.Length > 0 && layer < end; layer++)
                {
                    Fill(layer);
                    _ops.WritePinned(pinned[layer - first], values);
                }
                if (pinned.Length == 0) Fill(first);
                using var uploadedMod = pinned.Length == 0 ? _ops.Upload(values, TensorShape.D1(values.Length), exact: true) : null;
                _images.BeginBatch();
                try
                {
                    for (int layer = first; layer < end; layer++) Record(layer, first);
                }
                finally { _images.EndBatch(); }
                void Record(int layer, int firstLayer)
                {
                    var w = _blocks[layer];
                    var mod = pinned.Length == 0 ? uploadedMod! : pinned[layer - firstLayer];

                    void Product(CoreTensor output, CoreTensor input, CoreTensor weight, DeviceLowRank? change, int inDim, int outDim)
                    {
                        _ops.Sgemm(output, input, weight, rows, inDim, outDim);
                        Change(output, input, change, inDim, outDim);
                    }
                    void Change(CoreTensor output, CoreTensor input, DeviceLowRank? change, int inDim, int outDim)
                    {
                        if (change is not null) change.AddTo(_ops, output, input, rows, inDim, outDim, b.AddOns!.Low, outDim == d ? b.AddOns.Hidden : outDim == kv ? b.AddOns.Narrow : b.AddOns.GateUp);
                    }

                    // An add-on also needs the normalised rows themselves, which the combined step does not write.
                    void AddNormProducts(bool add, int gate, int shift, int scale, ReadOnlySpan<(CoreTensor C, CoreTensor B, int N)> products)
                    {
                        if (add && w.AddOns is null)
                        {
                            _ops.AddNormSgemm(hidden, b.Out, b.Normed, mod, rows, d, gate, shift, scale, _p.Eps, products);
                            return;
                        }
                        if (add) _ops.ScaleGateAdd(hidden, b.Out, mod, rows, d, gate);
                        _ops.AdaLNModulate(b.Normed, hidden, mod, rows, d, shift, scale, isRmsNorm: true, _p.Eps);
                        _ops.SgemmEach(b.Normed, rows, d, products);
                    }

                    AddNormProducts(layer > 0, gateBefore, shift1, scale1, [(b.Q, w.Q, d), (b.NarrowK, w.K, kv), (b.NarrowV, w.V, kv), (b.Gate, w.Gate, d)]);
                    Change(b.Q, b.Normed, w.AddOns?.Q, d, d);
                    Change(b.NarrowK, b.Normed, w.AddOns?.K, d, kv);
                    Change(b.NarrowV, b.Normed, w.AddOns?.V, d, kv);
                    Change(b.Gate, b.Normed, w.AddOns?.Gate, d, d);
                    if (_images.SupportsJointGqa(heads, kvHeads, headDim))
                    {
                        _ops.HeadNormRope(b.Q, w.NormQ, b.Cos, b.Sin, rows, heads, headDim, _p.Eps);
                        _ops.HeadNormRope(b.NarrowK, w.NormK, b.Cos, b.Sin, rows, kvHeads, headDim, _p.Eps);
                        _images.JointGqa(b.Attention, b.Q, b.NarrowK, b.NarrowV, rows, heads, kvHeads, headDim);
                    }
                    else
                    {
                        _ops.RepeatInterleaveHeads(b.K, b.NarrowK, rows, kvHeads, heads / kvHeads, headDim);
                        _ops.RepeatInterleaveHeads(b.V, b.NarrowV, rows, kvHeads, heads / kvHeads, headDim);
                        _ops.QKNorm(b.Q, b.K, w.NormQ, w.NormK, rows, heads, headDim, _p.Eps);
                        _ops.Flux2DRoPE(b.Q, b.K, b.Cos, b.Sin, 0, rows, heads, headDim);
                        _images.MultiHeadAttentionTiled(b.Attention, b.Q, b.K, b.V, rows, rows, heads, headDim);
                    }
                    if (w.AddOns?.Out is { } changeOut)
                    {
                        _ops.SigmoidMulInPlace(b.Attention, b.Gate);
                        Product(b.Out, b.Attention, w.Out, changeOut, d, d);
                    }
                    else
                    {
                        _ops.SgemmSigmoidGate(b.Out, b.Attention, b.Gate, w.Out, rows, d, d);
                    }

                    AddNormProducts(true, gate1, shift2, scale2, [(b.GateUp, w.GateUp, 2 * mlp)]);
                    Change(b.GateUp, b.Normed, w.AddOns?.GateUp, d, 2 * mlp);
                    if (w.AddOns?.Down is { } down)
                    {
                        _ops.SiluGateMul(b.AddOns!.Gated, b.GateUp, rows, mlp);
                        Product(b.Out, b.AddOns.Gated, w.Down, down, mlp, d);
                    }
                    else
                    {
                        _ops.SgemmSiluGate(b.Out, b.GateUp, w.Down, rows, mlp, d);
                    }
                    if (layer == _p.NumLayers - 1) _ops.ScaleGateAdd(hidden, b.Out, mod, rows, d, gate2);
                }
            }
        }
        finally { Free(pinned); }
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
        var narrowK = Buffer(kv);
        var narrowV = Buffer(kv);
        bool joint = _images.SupportsJointGqa(_p.NumHeads, _p.NumKvHeads, _p.HeadDim);
        return _buffers = new Buffers(text, height, width, Table(cos), Table(sin), Buffer(d), Buffer(d), joint ? narrowK : Buffer(d), joint ? narrowV : Buffer(d), narrowK, narrowV,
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
