using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.GatedBlocks;

/// <summary><see cref="IGatedBlocks"/> on a graphics device: the rows go up once and come back after the last block.</summary>
internal sealed class GatedBlocksOnDevice : IGatedBlocks
{
    /// <summary>A product's matrix, its bias where it has one, and what add-ons change.</summary>
    private sealed record Layer(CoreTensor Weight, CoreTensor? Bias, DeviceLowRank? Change)
    {
        public IEnumerable<CoreTensor> Tensors => new[] { Weight, Bias }.OfType<CoreTensor>().Concat(DeviceLowRank.Tensors(Change));
    }

    private sealed record Block(Layer Q, Layer K, Layer V, Layer Out, Layer GateUp, Layer Down, CoreTensor NormQ, CoreTensor NormK)
    {
        public IEnumerable<CoreTensor> Tensors => new[] { Q, K, V, Out, GateUp, Down }.SelectMany(layer => layer.Tensors).Append(NormQ).Append(NormK);
    }

    private sealed record Buffers(int Rows, CoreTensor Normed, CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Attention, CoreTensor GateUp, CoreTensor? Gated, CoreTensor Out)
    {
        public IEnumerable<CoreTensor> Tensors => new[] { Normed, Q, K, V, Attention, GateUp, Gated, Out }.OfType<CoreTensor>();
    }

    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly GatedBlockShape _shape;
    private readonly DeviceLayers<Block> _blocks;
    private readonly CoreTensor? _unchanged;   // no shift and no scale, for normalising what a half of a block gives
    private Buffers? _buffers;
    // For add-ons: the thin product in the middle, and the change of a product by its width.
    private readonly int _maxRank;
    private readonly Dictionary<int, CoreTensor> _changes = [];
    private CoreTensor? _low;
    // Each block's keys and values of rows that came before, with room for those of the rows it is given.
    private (CoreTensor Keys, CoreTensor Values)[] _kept = [];
    private CoreTensor? _places;
    private int _before;

    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, GatedBlockShape s) =>
        QuantizedGpuUpload.BlocksFitOn(device, weights, s.Layers().Select(layer => (layer.Name + ".weight", layer.Rows, layer.Columns)));

    /// <param name="addOns">Changes to the products, or null. They are read as the blocks go up.</param>
    public GatedBlocksOnDevice(IComputeBackend device, IWeightLoader file, GatedBlockShape s, LowRankPairs? addOns = null)
    {
        _maxRank = addOns is null ? 0 : 2 * addOns.MaxRank;
        (_ops, _images, _shape) = ((IVisionOpsBackend)device, (IImageOpsBackend)device, s);
        if (s.NormedResults) _unchanged = device.Upload(new float[2 * s.Hidden], TensorShape.D1(2 * s.Hidden), exact: true);
        int[][] parts = [s.RowsOf(GatedBlockShape.Queries), s.RowsOf(GatedBlockShape.Keys), s.RowsOf(GatedBlockShape.Values)];
        _blocks = new DeviceLayers<Block>(device, s.Count, block =>
        {
            CoreTensor Vector(float[] values) => device.Upload(values, TensorShape.D1(values.Length), exact: true);
            Layer Whole(string name, int rows, int cols) => new(QuantizedGpuUpload.UploadMatrix(device, file, s.Name(block, name) + ".weight", TensorShape.D2(rows, cols)),
                s.Bias ? Vector(file.ReadF32(s.Name(block, name) + ".bias")) : null, DeviceLowRank.Upload(device, addOns?.Read(s.Name(block, name))));
            Layer Part(int part)
            {
                string name = s.Name(block, s.ProductOf(part));
                float[]? bias = s.Bias ? file.ReadF32(name + ".bias") : null;
                return new(QuantizedGpuUpload.UploadRows(device, file, name + ".weight", s.StoredRows(part), parts[part], s.Hidden), bias is null ? null : Vector(Array.ConvertAll(parts[part], row => bias[row])),
                    DeviceLowRank.Upload(device, addOns?.Read(name)?.WithRows(parts[part])));
            }
            Layer GateUp() => s.GateUp.Length == 1 ? Whole(s.GateUp[0], 2 * s.MlpHidden, s.Hidden)
                : new(QuantizedGpuUpload.UploadStacked(device, file, s.Name(block, s.GateUp[0]) + ".weight", s.Name(block, s.GateUp[1]) + ".weight", s.MlpHidden, s.Hidden),
                    s.Bias ? Vector([.. file.ReadF32(s.Name(block, s.GateUp[0]) + ".bias"), .. file.ReadF32(s.Name(block, s.GateUp[1]) + ".bias")]) : null,
                    DeviceLowRank.Upload(device, addOns?.ReadStacked(s.Name(block, s.GateUp[0]), s.Name(block, s.GateUp[1]), s.MlpHidden)));
            return new Block(Part(GatedBlockShape.Queries), Part(GatedBlockShape.Keys), Part(GatedBlockShape.Values), Whole(s.Out, s.Hidden, s.Inner),
                GateUp(), Whole(s.Down, s.Hidden, s.MlpHidden), Vector(s.HeadNorm(file, block, s.NormQ)), Vector(s.HeadNorm(file, block, s.NormK)));
        }, block => Free(block.Tensors));
    }

    /// <summary>Lets the rows of every later run see rows that came before them.</summary>
    /// <param name="rows">How many came before.</param>
    /// <param name="most">The most rows that a run will have.</param>
    /// <param name="kept">A block's keys and values of the rows before [rows, KeyHeads * HeadDim], normalised and turned.</param>
    public void Remember(int rows, int most, Func<int, (float[] Keys, float[] Values)> kept)
    {
        Forget();
        _before = rows;
        _places = Uploaded([.. Enumerable.Range(0, most).Select(i => (float)i)], TensorShape.D1(most));
        _kept = new (CoreTensor, CoreTensor)[_shape.Count];
        var all = TensorShape.D2(rows + most, _shape.Inner);
        for (int block = 0; block < _shape.Count; block++)
        {
            var (keys, values) = kept(block);
            _kept[block] = (Uploaded(_shape.Arranged(keys, GatedBlockShape.Keys, rows, most), all), Uploaded(_shape.Arranged(values, GatedBlockShape.Values, rows, most), all));
        }
    }

    private void Forget()
    {
        if (_places is null) return;
        Free(_kept.SelectMany(block => new[] { block.Keys, block.Values }).OfType<CoreTensor>().Append(_places));
        (_kept, _places, _before) = ([], null, 0);
    }

    private CoreTensor Uploaded(float[] values, TensorShape shape) => _ops.Upload(values, shape, exact: true);

    public void Run(float[] x, (float[] Cos, float[] Sin) rope, IReadOnlyList<BlockRows> kinds, Func<int, float[][]?> modulation)
    {
        int d = _shape.Hidden, rows = x.Length / d, inner = _shape.Inner, mlp = _shape.MlpHidden, heads = _shape.Heads, headDim = _shape.HeadDim;
        var b = BuffersFor(rows);
        using var hidden = _ops.Upload(x, TensorShape.D2(rows, d), exact: true);
        using var cos = _ops.Upload(rope.Cos, TensorShape.D2(rows, headDim / 2), exact: true);
        using var sin = _ops.Upload(rope.Sin, TensorShape.D2(rows, headDim / 2), exact: true);

        void Product(CoreTensor output, CoreTensor input, Layer layer, int inDim, int outDim)
        {
            _ops.Sgemm(output, input, layer.Weight, rows, inDim, outDim);
            Finish(output, input, layer, inDim, outDim);
        }
        void Finish(CoreTensor output, CoreTensor input, Layer layer, int inDim, int outDim)
        {
            AddBias(output, layer, outDim);
            if (layer.Change is not { } change) return;
            _low ??= _ops.Allocate(TensorShape.D2(rows, _maxRank));
            if (!_changes.TryGetValue(outDim, out var buffer)) _changes[outDim] = buffer = _ops.Allocate(TensorShape.D2(rows, outDim));
            change.AddTo(_ops, output, input, rows, inDim, outDim, _low, buffer);
        }
        void AddBias(CoreTensor output, Layer layer, int outDim)
        {
            if (layer.Bias is not null) _images.AddRowBroadcastInPlace(output, layer.Bias, rows, outDim);
        }

        // Every row's products, and its attention to every other.
        var submissions = new BlockSubmissions(_images, rows * ((long)d * (4 * inner + 3 * mlp) + 2L * (_before + rows) * inner));

        for (int block = 0; block < _shape.Count; block++)
        {
            if (modulation(block) is not { } kindValues) continue;
            var w = _blocks[block];
            var values = Array.ConvertAll(kindValues, kind => _ops.Upload(kind, TensorShape.D1(kind.Length), exact: true));

            void Normed(int shift)
            {
                for (int i = 0; i < kinds.Count; i++)
                    _ops.AdaLNModulate(b.Normed, hidden, values[i], kinds[i].Count, d, shift, shift + d, isRmsNorm: true, _shape.Eps, kinds[i].Start);
            }
            void AddWeighted(int weight)
            {
                var change = b.Out;
                if (_unchanged is not null) _ops.AdaLNModulate(change = b.Normed, b.Out, _unchanged, rows, d, 0, d, isRmsNorm: true, _shape.Eps);
                for (int i = 0; i < kinds.Count; i++) _ops.ScaleGateAdd(hidden, change, values[i], kinds[i].Count, d, weight, kinds[i].Start);
            }

            submissions.Begin();
            Normed(0);
            _ops.SgemmEach(b.Normed, rows, d, [(b.Q, w.Q.Weight, inner), (b.K, w.K.Weight, inner), (b.V, w.V.Weight, inner)]);
            Finish(b.Q, b.Normed, w.Q, d, inner);
            Finish(b.K, b.Normed, w.K, d, inner);
            Finish(b.V, b.Normed, w.V, d, inner);
            submissions.Next();
            _ops.QKNorm(b.Q, b.K, w.NormQ, w.NormK, rows, heads, headDim, _shape.Eps);
            _ops.Flux2DRoPE(b.Q, b.K, cos, sin, 0, rows, heads, headDim);
            var (keys, seen) = (b.K, b.V);
            if (_places is not null)
            {
                (keys, seen) = _kept[block];
                _ops.GatherRows(keys, _before, b.K, _places, rows, inner);
                _ops.GatherRows(seen, _before, b.V, _places, rows, inner);
            }
            _images.MultiHeadAttentionTiled(b.Attention, b.Q, keys, seen, rows, _before + rows, heads, headDim);
            Product(b.Out, b.Attention, w.Out, inner, d);
            AddWeighted(2 * d);
            submissions.Next();

            Normed(3 * d);
            Product(b.GateUp, b.Normed, w.GateUp, d, 2 * mlp);
            submissions.Next();
            if (b.Gated is null)   // one operation where it can be, but a change to the last product needs what goes into it
            {
                _ops.SgemmSiluGate(b.Out, b.GateUp, w.Down.Weight, rows, mlp, d);
                AddBias(b.Out, w.Down, d);
            }
            else
            {
                if (_shape.Gate == BlockGate.Situ) _ops.SituGateMul(b.Gated, b.GateUp, rows, mlp); else _ops.SiluGateMul(b.Gated, b.GateUp, rows, mlp);
                Product(b.Out, b.Gated, w.Down, mlp, d);
            }
            AddWeighted(5 * d);
            submissions.End();
            Free(values);
        }
        _ops.Synchronize();
        _ops.Download(hidden, x);
    }

    private Buffers BuffersFor(int rows)
    {
        if (_buffers is { } kept && kept.Rows == rows) return kept;
        FreeBuffers();
        CoreTensor Buffer(int size) => _ops.Allocate(TensorShape.D2(rows, size));
        int inner = _shape.Inner;
        return _buffers = new Buffers(rows, Buffer(_shape.Hidden), Buffer(inner), Buffer(inner), Buffer(inner), Buffer(inner), Buffer(2 * _shape.MlpHidden),
            _shape.Gate == BlockGate.Situ || _maxRank > 0 ? Buffer(_shape.MlpHidden) : null, Buffer(_shape.Hidden));
    }

    private void FreeBuffers()
    {
        Free(_buffers?.Tensors);
        Free(_changes.Values);
        _changes.Clear();
        if (_low is not null) _ops.Free(_low);
        (_buffers, _low) = (null, null);
    }

    private void Free(IEnumerable<CoreTensor>? tensors)
    {
        foreach (var tensor in tensors ?? []) _ops.Free(tensor);
    }

    public void Dispose()
    {
        FreeBuffers();
        Forget();
        if (_unchanged is not null) _ops.Free(_unchanged);
        _blocks.Dispose();
    }
}
