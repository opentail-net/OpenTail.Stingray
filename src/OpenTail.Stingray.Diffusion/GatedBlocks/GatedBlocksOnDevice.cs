using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.GatedBlocks;

/// <summary><see cref="IGatedBlocks"/> on a graphics device: the rows go up once and come back after the last block.</summary>
internal sealed class GatedBlocksOnDevice : IGatedBlocks
{
    /// <summary>A product's matrix, and its bias where it has one.</summary>
    private sealed record Layer(CoreTensor Weight, CoreTensor? Bias);

    private sealed record Block(Layer Q, Layer K, Layer V, Layer Out, Layer GateUp, Layer Down, CoreTensor NormQ, CoreTensor NormK)
    {
        public IEnumerable<CoreTensor> Tensors => new[] { Q, K, V, Out, GateUp, Down }.SelectMany(layer => new[] { layer.Weight, layer.Bias }).OfType<CoreTensor>().Append(NormQ).Append(NormK);
    }

    private sealed record Buffers(int Rows, CoreTensor Normed, CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Attention, CoreTensor GateUp, CoreTensor? Gated, CoreTensor Out)
    {
        public IEnumerable<CoreTensor> Tensors => new[] { Normed, Q, K, V, Attention, GateUp, Gated, Out }.OfType<CoreTensor>();
    }

    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly GatedBlockShape _shape;
    private readonly DeviceLayers<Block> _blocks;
    private Buffers? _buffers;

    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, GatedBlockShape s) =>
        s.GateUp.Length == 1 && QuantizedGpuUpload.BlocksFitOn(device, weights, Enumerable.Range(0, s.Count).SelectMany(block => new[]
        {
            (s.Name(block, s.Out) + ".weight", s.Hidden, s.Inner), (s.Name(block, s.GateUp[0]) + ".weight", 2 * s.MlpHidden, s.Hidden), (s.Name(block, s.Down) + ".weight", s.Hidden, s.MlpHidden),
        }.Concat(s.Qkv.Select(name => (s.Name(block, name) + ".weight", 3 * s.Inner / s.Qkv.Length, s.Hidden)))));

    public GatedBlocksOnDevice(IComputeBackend device, IWeightLoader file, GatedBlockShape s)
    {
        (_ops, _images, _shape) = ((IVisionOpsBackend)device, (IImageOpsBackend)device, s);
        int[][] parts = [s.RowsOf(GatedBlockShape.Queries), s.RowsOf(GatedBlockShape.Keys), s.RowsOf(GatedBlockShape.Values)];
        _blocks = new DeviceLayers<Block>(device, s.Count, block =>
        {
            CoreTensor Vector(float[] values) => device.Upload(values, TensorShape.D1(values.Length), exact: true);
            Layer Whole(string name, int rows, int cols) => new(QuantizedGpuUpload.UploadMatrix(device, file, s.Name(block, name) + ".weight", TensorShape.D2(rows, cols)),
                s.Bias ? Vector(file.ReadF32(s.Name(block, name) + ".bias")) : null);
            Layer Part(int part)
            {
                string name = s.Name(block, s.ProductOf(part));
                float[]? bias = s.Bias ? file.ReadF32(name + ".bias") : null;
                return new(QuantizedGpuUpload.UploadRows(device, file, name + ".weight", parts[part], s.Hidden), bias is null ? null : Vector(Array.ConvertAll(parts[part], row => bias[row])));
            }
            return new Block(Part(GatedBlockShape.Queries), Part(GatedBlockShape.Keys), Part(GatedBlockShape.Values), Whole(s.Out, s.Hidden, s.Inner),
                Whole(s.GateUp[0], 2 * s.MlpHidden, s.Hidden), Whole(s.Down, s.Hidden, s.MlpHidden), Vector(s.HeadNorm(file, block, s.NormQ)), Vector(s.HeadNorm(file, block, s.NormK)));
        }, block => Free(block.Tensors));
    }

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
            AddBias(output, layer, outDim);
        }
        void AddBias(CoreTensor output, Layer layer, int outDim)
        {
            if (layer.Bias is not null) _images.AddRowBroadcastInPlace(output, layer.Bias, rows, outDim);
        }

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
                for (int i = 0; i < kinds.Count; i++) _ops.ScaleGateAdd(hidden, b.Out, values[i], kinds[i].Count, d, weight, kinds[i].Start);
            }

            // One submission per block: long enough to keep the device busy, short enough for a desktop that shares it.
            _images.BeginBatch();
            Normed(0);
            Product(b.Q, b.Normed, w.Q, d, inner);
            Product(b.K, b.Normed, w.K, d, inner);
            Product(b.V, b.Normed, w.V, d, inner);
            _ops.QKNorm(b.Q, b.K, w.NormQ, w.NormK, rows, heads, headDim, _shape.Eps);
            _ops.Flux2DRoPE(b.Q, b.K, cos, sin, 0, rows, heads, headDim);
            _images.MultiHeadAttentionTiled(b.Attention, b.Q, b.K, b.V, rows, rows, heads, headDim);
            Product(b.Out, b.Attention, w.Out, inner, d);
            AddWeighted(2 * d);

            Normed(3 * d);
            Product(b.GateUp, b.Normed, w.GateUp, d, 2 * mlp);
            if (b.Gated is null)
            {
                _ops.SgemmSiluGate(b.Out, b.GateUp, w.Down.Weight, rows, mlp, d);
                AddBias(b.Out, w.Down, d);
            }
            else
            {
                _ops.SituGateMul(b.Gated, b.GateUp, rows, mlp);
                Product(b.Out, b.Gated, w.Down, mlp, d);
            }
            AddWeighted(5 * d);
            _images.EndBatch();
            Free(values);
        }
        _ops.Synchronize();
        _ops.Download(hidden, x);
    }

    private Buffers BuffersFor(int rows)
    {
        if (_buffers is { } kept && kept.Rows == rows) return kept;
        Free(_buffers?.Tensors);
        CoreTensor Buffer(int size) => _ops.Allocate(TensorShape.D2(rows, size));
        int inner = _shape.Inner;
        return _buffers = new Buffers(rows, Buffer(_shape.Hidden), Buffer(inner), Buffer(inner), Buffer(inner), Buffer(inner), Buffer(2 * _shape.MlpHidden),
            _shape.Gate == BlockGate.Situ ? Buffer(_shape.MlpHidden) : null, Buffer(_shape.Hidden));
    }

    private void Free(IEnumerable<CoreTensor>? tensors)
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
