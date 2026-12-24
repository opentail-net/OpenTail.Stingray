using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>
/// The blocks of <see cref="Flux3KleinModel"/> on a graphics device. Each kind of rows runs its early blocks on its own tensor; then the
/// rows are copied into one joined tensor for the joint blocks, where each kind is modulated on its own rows. The working buffers belong
/// to one number of joined rows and are made anew when that changes; the blocks' weights are uploaded the first time a block runs.
/// With the turbo add-on, a block's matrices that the add-on changes get their low-rank product added after the packed one.
/// </summary>
internal sealed class Flux3KleinGpuBlocks : IDisposable
{
    /// <summary>A low-rank pair on the device: Down [Rank, in] and Up [out, Rank]; the change is Up (Down x).</summary>
    private sealed record LowRank(CoreTensor Down, CoreTensor Up);

    /// <summary>
    /// One block's weights: the attention and MLP matrices as the file stores them, the two head norm scales as they are, and for each
    /// matrix the add-on's pair when the add-on has one.
    /// </summary>
    private sealed record BlockWeights(CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Out, CoreTensor In, CoreTensor Down, CoreTensor NormQ, CoreTensor NormK)
    {
        public LowRank? QLr { get; init; }
        public LowRank? KLr { get; init; }
        public LowRank? VLr { get; init; }
        public LowRank? OutLr { get; init; }
        public LowRank? InLr { get; init; }
        public LowRank? DownLr { get; init; }

        public CoreTensor[] Tensors => [Q, K, V, Out, In, Down, NormQ, NormK, .. Pairs()];

        private IEnumerable<CoreTensor> Pairs()
        {
            foreach (var pair in new[] { QLr, KLr, VLr, OutLr, InLr, DownLr })
                if (pair is not null)
                {
                    yield return pair.Down;
                    yield return pair.Up;
                }
        }
    }

    /// <summary>The working buffers, for one number of joined rows. The add-on's four are made only with an add-on.</summary>
    private sealed record Buffers(int Rows, CoreTensor Normed, CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Attention, CoreTensor Out,
        CoreTensor GateUp, CoreTensor MlpOut)
    {
        /// <summary>The low-rank middle product [rows, Rank].</summary>
        public CoreTensor? Low { get; init; }

        /// <summary>A low-rank change of hidden width [rows, hidden].</summary>
        public CoreTensor? AddHidden { get; init; }

        /// <summary>A low-rank change of gate-and-value width [rows, 2 x mlp].</summary>
        public CoreTensor? AddGateUp { get; init; }

        /// <summary>The gated values SiluGateMul makes for the MLP's output [rows, mlp], used with an add-on.</summary>
        public CoreTensor? Gated { get; init; }

        public CoreTensor[] Tensors =>
            [Normed, Q, K, V, Attention, Out, GateUp, MlpOut, .. new[] { Low, AddHidden, AddGateUp, Gated }.Where(t => t is not null).Select(t => t!)];
    }

    /// <summary>The rows of one kind that one block acts on: from <paramref name="Start"/> on, with that kind's modulation [3 x hidden].</summary>
    private readonly record struct Stage(int Start, int Rows, CoreTensor Mod);

    private readonly IComputeBackend _device;
    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly IWeightLoader _file;
    private readonly Flux3KleinParams _p;
    private readonly Flux3KleinTurbo? _turbo;
    private readonly string[] _names;
    private readonly DeviceLayers<BlockWeights> _blocks;
    private readonly Dictionary<string, BlockWeights> _joinedLater = new(StringComparer.Ordinal);
    private Buffers? _buffers;

    /// <summary>Whether every block's matrices fit on the device, as <see cref="Flux3KleinModel"/> needs them there.</summary>
    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, Flux3KleinParams p)
    {
        var matrices = Flux3KleinModel.BlockNames(p).SelectMany(block => Flux3KleinModel.BlockMatrices(block, p));
        return QuantizedGpuUpload.BlocksFitOn(device, weights, matrices);
    }

    /// <param name="earlyStems">The kinds of rows <see cref="Run"/> will be given first, by the names of their early blocks, in the same order. The blocks of a kind that
    /// joins later, such as pictures to follow, are uploaded when they are needed.</param>
    public Flux3KleinGpuBlocks(IComputeBackend device, IWeightLoader file, Flux3KleinParams p, Flux3KleinTurbo? turbo, IReadOnlyList<string> earlyStems)
    {
        (_device, _ops, _images, _file, _p, _turbo) = (device, (IVisionOpsBackend)device, (IImageOpsBackend)device, file, p, turbo);
        // In the order of use.
        _names = [.. Enumerable.Range(0, p.EarlyBlocks).SelectMany(i => earlyStems.Select(stem => stem + i)), .. Enumerable.Range(0, p.SingleBlocks).Select(i => $"single_blocks.{i}")];
        _blocks = new DeviceLayers<BlockWeights>(device, _names.Length, i => Load(_names[i]), block => Free(block.Tensors));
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
                    Block(EarlyBlock(modes[m].EarlyStem + i), hidden[m], modes[m].Rows, cos[m], sin[m], b, [new Stage(0, modes[m].Rows, earlyMod[m])]);
            _images.BeginBatch();
            for (int m = 0; m < modes.Count; m++)
                _ops.RecordComputeCopyRegion(joint, (long)modes[m].Start * d * sizeof(float), hidden[m], 0, (long)modes[m].Rows * d * sizeof(float));
            _images.EndBatch();

            var stages = modes.Select((mode, m) => new Stage(mode.Start, mode.Rows, singleMod[m])).ToArray();
            for (int i = 0; i < _p.SingleBlocks; i++)
                Block(_blocks[_names.Length - _p.SingleBlocks + i], joint, total, jointCos, jointSin, b, stages);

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
    /// A block with no add-on records exactly the operations it always did.
    /// </summary>
    private void Block(BlockWeights w, CoreTensor x, int rows, CoreTensor cos, CoreTensor sin, Buffers b, IReadOnlyList<Stage> stages)
    {
        int d = _p.HiddenSize, mlp = _p.MlpHidden, heads = _p.NumHeads, headDim = _p.HeadDim;
        // One submission per block: long enough to keep the device busy, short enough for a desktop that shares it.
        _images.BeginBatch();
        foreach (var s in stages)
            _ops.AdaLNModulate(b.Normed, x, s.Mod, s.Rows, d, shiftOffset: 0, scaleOffset: d, isRmsNorm: false, eps: _p.Eps, startToken: s.Start);
        _ops.Sgemm(b.Q, b.Normed, w.Q, rows, d, d);
        if (w.QLr is { } ql) LowRankAdd(b.Q, b.Normed, ql, rows, d, d, b);
        _ops.Sgemm(b.K, b.Normed, w.K, rows, d, d);
        if (w.KLr is { } kl) LowRankAdd(b.K, b.Normed, kl, rows, d, d, b);
        _ops.Sgemm(b.V, b.Normed, w.V, rows, d, d);
        if (w.VLr is { } vl) LowRankAdd(b.V, b.Normed, vl, rows, d, d, b);
        _ops.QKNorm(b.Q, b.K, w.NormQ, w.NormK, rows, heads, headDim, _p.Eps);
        _ops.Flux2DRoPE(b.Q, b.K, cos, sin, 0, rows, heads, headDim);
        _images.MultiHeadAttentionTiled(b.Attention, b.Q, b.K, b.V, rows, rows, heads, headDim);
        _ops.Sgemm(b.Out, b.Attention, w.Out, rows, d, d);
        if (w.OutLr is { } ol) LowRankAdd(b.Out, b.Attention, ol, rows, d, d, b);
        _ops.Sgemm(b.GateUp, b.Normed, w.In, rows, d, 2 * mlp);
        if (w.InLr is { } il) LowRankAdd(b.GateUp, b.Normed, il, rows, d, 2 * mlp, b);
        if (w.DownLr is { } dl)
        {
            // The packed product takes its gated values as they are, so they are made first and used for the low-rank product too.
            _ops.SiluGateMul(b.Gated!, b.GateUp, rows, mlp);
            _ops.Sgemm(b.MlpOut, b.Gated!, w.Down, rows, mlp, d);
            LowRankAdd(b.MlpOut, b.Gated!, dl, rows, mlp, d, b);
        }
        else
        {
            _ops.SgemmSiluGate(b.MlpOut, b.GateUp, w.Down, rows, mlp, d);
        }
        foreach (var s in stages)
        {
            _ops.ScaleGateAdd(x, b.Out, s.Mod, s.Rows, d, gateOffset: 2 * d, startToken: s.Start);
            _ops.ScaleGateAdd(x, b.MlpOut, s.Mod, s.Rows, d, gateOffset: 2 * d, startToken: s.Start);
        }
        _images.EndBatch();
    }

    /// <summary>
    /// dst += Up (Down src), over the rows of a block. The middle product and the change are the buffers of the add-on; the device's barrier
    /// after each dispatch orders them.
    /// </summary>
    /// <param name="dst">The packed product's output, [rows, outDim] (its buffer is at least that long).</param>
    /// <param name="src">The input the packed product read, [rows, inDim].</param>
    private void LowRankAdd(CoreTensor dst, CoreTensor src, LowRank pair, int rows, int inDim, int outDim, Buffers b)
    {
        var change = outDim == _p.HiddenSize ? b.AddHidden! : b.AddGateUp!;
        _ops.Sgemm(b.Low!, src, pair.Down, rows, inDim, Flux3KleinTurbo.Rank);
        _ops.Sgemm(change, b.Low!, pair.Up, rows, Flux3KleinTurbo.Rank, outDim);
        _device.AddInPlace(dst, change);
    }

    private BlockWeights EarlyBlock(string name)
    {
        int at = Array.IndexOf(_names, name);
        if (at >= 0) return _blocks[at];
        if (!_joinedLater.TryGetValue(name, out var block)) _joinedLater[name] = block = Load(name);
        return block;
    }

    private BlockWeights Load(string block)
    {
        int d = _p.HiddenSize, mlp = _p.MlpHidden;
        CoreTensor Matrix(string name, int rows, int cols) =>
            QuantizedGpuUpload.UploadMatrix(_device, _file, $"{block}.{name}.weight", TensorShape.D2(rows, cols));
        // The add-on's pair for a matrix, at the precision the device multiplies fastest.
        LowRank? Pair(string name, int rows, int cols)
        {
            string matrix = $"{block}.{name}.weight";
            if (_turbo is null || !_turbo.Contains(matrix)) return null;
            var (down, up) = _turbo.ReadPair(matrix);
            return new LowRank(QuantizedGpuUpload.UploadFloats(_device, down, TensorShape.D2(Flux3KleinTurbo.Rank, cols)),
                QuantizedGpuUpload.UploadFloats(_device, up, TensorShape.D2(rows, Flux3KleinTurbo.Rank)));
        }
        // The norm scales are used as they are stored.
        CoreTensor Scale(string name) => _device.Upload(_file.ReadF32($"{block}.norm.{name}.scale"), TensorShape.D1(_p.HeadDim), exact: true);
        return new BlockWeights(Matrix("q_proj", d, d), Matrix("k_proj", d, d), Matrix("v_proj", d, d), Matrix("attn_out", d, d),
            Matrix("mlp_in", 2 * mlp, d), Matrix("mlp_out", d, mlp), Scale("query_norm"), Scale("key_norm"))
        {
            QLr = Pair("q_proj", d, d),
            KLr = Pair("k_proj", d, d),
            VLr = Pair("v_proj", d, d),
            OutLr = Pair("attn_out", d, d),
            InLr = Pair("mlp_in", 2 * mlp, d),
            DownLr = Pair("mlp_out", d, mlp),
        };
    }

    private Buffers BuffersFor(int rows)
    {
        if (_buffers is { } kept && kept.Rows == rows) return kept;
        if (_buffers is not null) Free(_buffers.Tensors);
        int d = _p.HiddenSize, mlp = _p.MlpHidden;
        CoreTensor Buffer(int size) => _ops.Allocate(TensorShape.D2(rows, size));
        bool turbo = _turbo is not null;
        return _buffers = new Buffers(rows, Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(d), Buffer(2 * mlp), Buffer(d))
        {
            Low = turbo ? Buffer(Flux3KleinTurbo.Rank) : null,
            AddHidden = turbo ? Buffer(d) : null,
            AddGateUp = turbo ? Buffer(2 * mlp) : null,
            Gated = turbo ? Buffer(mlp) : null,
        };
    }

    private void Free(CoreTensor[] tensors)
    {
        foreach (var tensor in tensors) _device.Free(tensor);
    }

    public void Dispose()
    {
        if (_buffers is not null) Free(_buffers.Tensors);
        _buffers = null;
        _blocks.Dispose();
        foreach (var block in _joinedLater.Values) Free(block.Tensors);
        _joinedLater.Clear();
    }
}
