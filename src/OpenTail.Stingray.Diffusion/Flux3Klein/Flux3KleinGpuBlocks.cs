using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>
/// The blocks of <see cref="Flux3KleinModel"/> on a graphics device. Each kind of rows runs its early blocks on its own tensor; then the
/// rows are copied into one joined tensor for the joint blocks, where each kind is modulated on its own rows. The working buffers belong
/// to one number of joined rows and are made anew when that changes; the blocks' weights are uploaded the first time a block runs.
/// </summary>
internal sealed class Flux3KleinGpuBlocks : IDisposable
{
    /// <summary>One block's weights: the attention and MLP matrices as the file stores them, and the two head norm scales as they are.</summary>
    private sealed record BlockWeights(CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Out, CoreTensor In, CoreTensor Down, CoreTensor NormQ, CoreTensor NormK)
    {
        public CoreTensor[] Tensors => [Q, K, V, Out, In, Down, NormQ, NormK];
    }

    private sealed record Buffers(int Rows, CoreTensor Normed, CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Attention, CoreTensor Out,
        CoreTensor GateUp, CoreTensor MlpOut)
    {
        public CoreTensor[] Tensors => [Normed, Q, K, V, Attention, Out, GateUp, MlpOut];
    }

    /// <summary>The rows of one kind that one block acts on: from <paramref name="Start"/> on, with that kind's modulation [3 x hidden].</summary>
    private readonly record struct Stage(int Start, int Rows, CoreTensor Mod);

    private readonly IComputeBackend _device;
    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly IWeightLoader _file;
    private readonly Flux3KleinParams _p;
    private readonly Dictionary<string, BlockWeights> _blocks = new(StringComparer.Ordinal);
    private Buffers? _buffers;

    /// <summary>Whether every block's matrices fit on the device, as <see cref="Flux3KleinModel"/> needs them there.</summary>
    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, Flux3KleinParams p)
    {
        int d = p.HiddenSize, mlp = p.MlpHidden;
        var matrices = Flux3KleinModel.BlockNames(p).SelectMany(block => new[]
        {
            ("q_proj", d, d), ("k_proj", d, d), ("v_proj", d, d), ("attn_out", d, d), ("mlp_in", 2 * mlp, d), ("mlp_out", d, mlp),
        }.Select(m => ($"{block}.{m.Item1}.weight", m.Item2, m.Item3)));
        return QuantizedGpuUpload.BlocksFitOn(device, weights, matrices);
    }

    public Flux3KleinGpuBlocks(IComputeBackend device, IWeightLoader file, Flux3KleinParams p)
    {
        (_device, _ops, _images, _file, _p) = (device, (IVisionOpsBackend)device, (IImageOpsBackend)device, file, p);
    }

    /// <summary>All joined rows through every block, on the device.</summary>
    /// <param name="modes">The kinds of rows in joined order, with their own hidden states and rotary tables.</param>
    /// <param name="early">Each kind's modulation for its early blocks: shift, scale, gate, each of the hidden size.</param>
    /// <param name="single">Each kind's modulation for the joint blocks.</param>
    /// <returns>The joined rows after the last block, [total, hidden].</returns>
    public float[] Run(IReadOnlyList<Flux3KleinMode> modes, float[][] early, float[][] single)
    {
        int d = _p.HiddenSize, total = modes.Sum(mode => mode.Rows), pairs = _p.HeadDim / 2;
        var b = BuffersFor(total);
        var owned = new List<CoreTensor>();
        CoreTensor Own(CoreTensor tensor)
        {
            owned.Add(tensor);
            return tensor;
        }
        CoreTensor Table(float[] values, int rows) => Own(_ops.Upload(values, TensorShape.D2(rows, pairs), exact: true));

        try
        {
            var hidden = new CoreTensor[modes.Count];
            var cos = new CoreTensor[modes.Count];
            var sin = new CoreTensor[modes.Count];
            var earlyMod = new CoreTensor[modes.Count];
            var singleMod = new CoreTensor[modes.Count];
            for (int m = 0; m < modes.Count; m++)
            {
                var mode = modes[m];
                hidden[m] = Own(_ops.Upload(mode.Hidden, TensorShape.D2(mode.Rows, d), exact: true));
                cos[m] = Table(mode.Cos, mode.Rows);
                sin[m] = Table(mode.Sin, mode.Rows);
                earlyMod[m] = Own(_device.Upload(early[m], TensorShape.D1(3 * d), exact: true));
                singleMod[m] = Own(_device.Upload(single[m], TensorShape.D1(3 * d), exact: true));
            }
            var jointCos = Table(modes.SelectMany(mode => mode.Cos).ToArray(), total);
            var jointSin = Table(modes.SelectMany(mode => mode.Sin).ToArray(), total);
            var joint = Own(_ops.Allocate(TensorShape.D2(total, d)));

            // Each kind's early blocks on its own rows, then the rows are copied into the joined tensor.
            for (int i = 0; i < _p.EarlyBlocks; i++)
                for (int m = 0; m < modes.Count; m++)
                    Block(WeightsOf(modes[m].EarlyStem + i), hidden[m], modes[m].Rows, cos[m], sin[m], b, [new Stage(0, modes[m].Rows, earlyMod[m])]);
            _images.BeginBatch();
            for (int m = 0; m < modes.Count; m++)
                _ops.RecordComputeCopyRegion(joint, (long)modes[m].Start * d * sizeof(float), hidden[m], 0, (long)modes[m].Rows * d * sizeof(float));
            _images.EndBatch();

            var stages = modes.Select((mode, m) => new Stage(mode.Start, mode.Rows, singleMod[m])).ToArray();
            for (int i = 0; i < _p.SingleBlocks; i++)
                Block(WeightsOf($"single_blocks.{i}"), joint, total, jointCos, jointSin, b, stages);

            _ops.Synchronize();
            var result = new float[total * d];
            _ops.Download(joint, result);
            return result;
        }
        finally
        {
            foreach (var tensor in owned) _device.Free(tensor);
        }
    }

    /// <summary>
    /// One block on the device, over <paramref name="rows"/> rows of <paramref name="x"/>. Attention and MLP read the same modulated
    /// normalisation; their two outputs are each gated by the stage's gate, which is the same as gating their sum once.
    /// </summary>
    private void Block(BlockWeights w, CoreTensor x, int rows, CoreTensor cos, CoreTensor sin, Buffers b, IReadOnlyList<Stage> stages)
    {
        int d = _p.HiddenSize, mlp = _p.MlpHidden, heads = _p.NumHeads, headDim = _p.HeadDim;
        // One submission per block: long enough to keep the device busy, short enough for a desktop that shares it.
        _images.BeginBatch();
        foreach (var s in stages)
            _ops.AdaLNModulate(b.Normed, x, s.Mod, s.Rows, d, shiftOffset: 0, scaleOffset: d, isRmsNorm: false, eps: _p.Eps, startToken: s.Start);
        _ops.Sgemm(b.Q, b.Normed, w.Q, rows, d, d);
        _ops.Sgemm(b.K, b.Normed, w.K, rows, d, d);
        _ops.Sgemm(b.V, b.Normed, w.V, rows, d, d);
        _ops.QKNorm(b.Q, b.K, w.NormQ, w.NormK, rows, heads, headDim, _p.Eps);
        _ops.Flux2DRoPE(b.Q, b.K, cos, sin, 0, rows, heads, headDim);
        _images.MultiHeadAttentionTiled(b.Attention, b.Q, b.K, b.V, rows, rows, heads, headDim);
        _ops.Sgemm(b.Out, b.Attention, w.Out, rows, d, d);
        _ops.Sgemm(b.GateUp, b.Normed, w.In, rows, d, 2 * mlp);
        _ops.SgemmSiluGate(b.MlpOut, b.GateUp, w.Down, rows, mlp, d);
        foreach (var s in stages)
        {
            _ops.ScaleGateAdd(x, b.Out, s.Mod, s.Rows, d, gateOffset: 2 * d, startToken: s.Start);
            _ops.ScaleGateAdd(x, b.MlpOut, s.Mod, s.Rows, d, gateOffset: 2 * d, startToken: s.Start);
        }
        _images.EndBatch();
    }

    /// <summary>The weights of one block, uploaded the first time it is needed and kept.</summary>
    private BlockWeights WeightsOf(string block)
    {
        if (_blocks.TryGetValue(block, out var known)) return known;
        int d = _p.HiddenSize, mlp = _p.MlpHidden;
        CoreTensor Matrix(string name, int rows, int cols) =>
            QuantizedGpuUpload.UploadMatrix(_device, _file, $"{block}.{name}.weight", TensorShape.D2(rows, cols));
        // The norm scales are used as they are stored.
        CoreTensor Scale(string name) => _device.Upload(_file.ReadF32($"{block}.norm.{name}.scale"), TensorShape.D1(_p.HeadDim), exact: true);
        return _blocks[block] = new BlockWeights(Matrix("q_proj", d, d), Matrix("k_proj", d, d), Matrix("v_proj", d, d), Matrix("attn_out", d, d),
            Matrix("mlp_in", 2 * mlp, d), Matrix("mlp_out", d, mlp), Scale("query_norm"), Scale("key_norm"));
    }

    private Buffers BuffersFor(int rows)
    {
        if (_buffers is { } kept && kept.Rows == rows) return kept;
        if (_buffers is not null) Free(_buffers.Tensors);
        int d = _p.HiddenSize;
        CoreTensor Buffer(int size) => _ops.Allocate(TensorShape.D2(rows, size));
        return _buffers = new Buffers(rows, Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(2 * _p.MlpHidden), Buffer(d));
    }

    private void Free(CoreTensor[] tensors)
    {
        foreach (var tensor in tensors) _device.Free(tensor);
    }

    public void Dispose()
    {
        if (_buffers is not null) Free(_buffers.Tensors);
        _buffers = null;
        foreach (var block in _blocks.Values) Free(block.Tensors);
        _blocks.Clear();
    }
}
