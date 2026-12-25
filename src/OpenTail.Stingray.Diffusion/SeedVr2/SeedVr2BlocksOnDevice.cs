using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.GatedBlocks;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.SeedVr2;

/// <summary><see cref="ISeedVr2Blocks"/> on a graphics device: the rows go up once and the picture's come back after the last block.</summary>
internal sealed class SeedVr2BlocksOnDevice : ISeedVr2Blocks
{
    private const int Picture = 0, Prompt = 1;

    /// <summary>A block's weights for one kind of rows.</summary>
    private sealed record Weights(CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor NormQ, CoreTensor NormK, CoreTensor Out, CoreTensor OutBias, CoreTensor GateUp, CoreTensor Down)
    {
        public IEnumerable<CoreTensor> Tensors => [Q, K, V, NormQ, NormK, Out, OutBias, GateUp, Down];
    }

    /// <summary>The rows of one kind on their way through a block.</summary>
    private sealed record Rows(int Count, CoreTensor Hidden, CoreTensor Normed, CoreTensor Q, CoreTensor K, CoreTensor V, CoreTensor Attention, CoreTensor GateUp, CoreTensor Out)
    {
        public IEnumerable<CoreTensor> Tensors => [Hidden, Normed, Q, K, V, Attention, GateUp, Out];
    }

    private readonly IVisionOpsBackend _ops;
    private readonly IImageOpsBackend _images;
    private readonly SeedVr2Shape _shape;
    private readonly DeviceLayers<Weights[]> _blocks;

    public static bool FitsOn(IComputeBackend? device, IWeightLoader weights, SeedVr2Shape shape) => QuantizedGpuUpload.BlocksFitOn(device, weights, shape.Matrices());

    public SeedVr2BlocksOnDevice(IComputeBackend device, IWeightLoader file, SeedVr2Shape shape)
    {
        (_ops, _images, _shape) = ((IVisionOpsBackend)device, (IImageOpsBackend)device, shape);
        int d = shape.Hidden, mlp = shape.MlpHidden;
        _blocks = new DeviceLayers<Weights[]>(device, shape.Blocks, block => [.. Enumerable.Range(0, shape.KindsOf(block)).Select((int kind) =>
        {
            string Name(string layer) => shape.Name(block, layer, kind);
            CoreTensor Part(int part) => QuantizedGpuUpload.UploadRows(device, file, Name("attn.proj_qkv"), 3 * d, [.. Enumerable.Range(part * d, d)], d);
            CoreTensor Vector(string name) => Uploaded(file.ReadF32(name));
            return new Weights(Part(0), Part(1), Part(2), Vector(Name("attn.norm_q")), Vector(Name("attn.norm_k")),
                QuantizedGpuUpload.UploadMatrix(device, file, Name("attn.proj_out"), TensorShape.D2(d, d)), Vector(shape.Name(block, "attn.proj_out", kind, ".bias")),
                QuantizedGpuUpload.UploadStacked(device, file, shape.Name(block, "mlp", kind, ".proj_in_gate.weight"), shape.Name(block, "mlp", kind, ".proj_in.weight"), mlp, d),
                QuantizedGpuUpload.UploadMatrix(device, file, shape.Name(block, "mlp", kind, ".proj_out.weight"), TensorShape.D2(d, mlp)));
        })], kinds => Free(kinds.SelectMany(weights => weights.Tensors)));
    }

    public void Run(float[] picture, float[] text, SeedVr2Layout layout, Func<int, int, float[]> modulation)
    {
        const int HeadDim = SeedVr2Shape.HeadDim;
        int d = _shape.Hidden, mlp = _shape.MlpHidden, heads = _shape.Heads, prompt = text.Length / d;
        var used = new List<CoreTensor>();
        CoreTensor Kept(CoreTensor tensor)
        {
            used.Add(tensor);
            return tensor;
        }
        CoreTensor Buffer(int rows, int size) => _ops.Allocate(TensorShape.D2(rows, size));
        Rows RowsFor(float[] x)
        {
            int count = x.Length / d;
            var rows = new Rows(count, _ops.Upload(x, TensorShape.D2(count, d), exact: true), Buffer(count, d), Buffer(count, d), Buffer(count, d), Buffer(count, d), Buffer(count, d), Buffer(count, 2 * mlp), Buffer(count, d));
            used.AddRange(rows.Tensors);
            return rows;
        }
        (CoreTensor Cos, CoreTensor Sin) Turns((float[] Cos, float[] Sin) rope) => (Kept(Uploaded(rope.Cos)), Kept(Uploaded(rope.Sin)));

        try
        {
            Rows[] kinds = [RowsFor(picture), RowsFor(text)];
            var turns = Array.ConvertAll(layout.Rope, Turns);
            var textTurns = Turns(layout.TextRope);
            var windows = Array.ConvertAll(layout.Windows, (int[][] cut) => Array.ConvertAll(cut, (int[] tokens) => (tokens.Length, Rows: Kept(Uploaded(Array.ConvertAll(tokens, token => (float)token))))));
            var words = Kept(Uploaded([.. Enumerable.Range(0, prompt).Select(i => (float)i)]));
            int largest = prompt + layout.Windows.Max(cut => cut.Max(tokens => tokens.Length));
            CoreTensor q = Kept(Buffer(largest, d)), k = Kept(Buffer(largest, d)), v = Kept(Buffer(largest, d)), attended = Kept(Buffer(largest, d));

            var submissions = new BlockSubmissions(_images, (kinds[Picture].Count + prompt) * (d * (4L * d + 3L * mlp) + 2L * largest * d));
            for (int block = 0; block < _shape.Blocks; block++)
            {
                bool last = block == _shape.Blocks - 1;   // the prompt's rows are not needed after its attention
                var weights = _blocks[block];
                CoreTensor[] values = [Uploaded(modulation(block, Picture)), Uploaded(modulation(block, Prompt))];

                submissions.Begin();
                for (int kind = 0; kind < kinds.Length; kind++)
                {
                    var (rows, w) = (kinds[kind], weights[kind % weights.Length]);
                    var (cos, sin) = kind == Picture ? turns[block % 2] : textTurns;
                    _ops.AdaLNModulate(rows.Normed, rows.Hidden, values[kind], rows.Count, d, 0, d, isRmsNorm: true, SeedVr2Shape.Eps);
                    _ops.Sgemm(rows.Q, rows.Normed, w.Q, rows.Count, d, d);
                    _ops.Sgemm(rows.K, rows.Normed, w.K, rows.Count, d, d);
                    _ops.Sgemm(rows.V, rows.Normed, w.V, rows.Count, d, d);
                    _ops.QKNorm(rows.Q, rows.K, w.NormQ, w.NormK, rows.Count, heads, HeadDim, SeedVr2Shape.Eps);
                    _ops.Flux2DRoPE(rows.Q, rows.K, cos, sin, 0, rows.Count, heads, HeadDim);
                }
                submissions.Next();

                var cut = windows[block % 2];
                for (int window = 0; window < cut.Length; window++)
                {
                    var (count, tokens) = cut[window];
                    foreach (var (to, cells, all) in new[] { (q, kinds[Picture].Q, kinds[Prompt].Q), (k, kinds[Picture].K, kinds[Prompt].K), (v, kinds[Picture].V, kinds[Prompt].V) })
                    {
                        _ops.GatherRows(to, 0, cells, tokens, count, d);
                        _ops.GatherRows(to, count, all, words, prompt, d);
                    }
                    _images.MultiHeadAttentionTiled(attended, q, k, v, count + prompt, count + prompt, heads, HeadDim);
                    _ops.ScatterRows(kinds[Picture].Attention, attended, 0, tokens, count, d);
                    if (!last) _ops.ScatterRows(kinds[Prompt].Attention, attended, count, words, prompt, d, 1f / cut.Length, add: window > 0);
                }
                submissions.Next();

                for (int kind = 0; kind < (last ? 1 : kinds.Length); kind++)
                {
                    var (rows, w) = (kinds[kind], weights[kind % weights.Length]);
                    _ops.Sgemm(rows.Out, rows.Attention, w.Out, rows.Count, d, d);
                    _images.AddRowBroadcastInPlace(rows.Out, w.OutBias, rows.Count, d);
                    _ops.ScaleGateAdd(rows.Hidden, rows.Out, values[kind], rows.Count, d, 2 * d);

                    _ops.AdaLNModulate(rows.Normed, rows.Hidden, values[kind], rows.Count, d, 3 * d, 4 * d, isRmsNorm: true, SeedVr2Shape.Eps);
                    _ops.Sgemm(rows.GateUp, rows.Normed, w.GateUp, rows.Count, d, 2 * mlp);
                    submissions.Next();
                    _ops.SgemmSiluGate(rows.Out, rows.GateUp, w.Down, rows.Count, mlp, d);
                    _ops.ScaleGateAdd(rows.Hidden, rows.Out, values[kind], rows.Count, d, 5 * d);
                }
                submissions.End();
                Free(values);
            }
            _ops.Synchronize();
            _ops.Download(kinds[Picture].Hidden, picture);
        }
        finally
        {
            Free(used);
        }
    }

    private CoreTensor Uploaded(float[] values) => _ops.Upload(values, TensorShape.D1(values.Length), exact: true);

    private void Free(IEnumerable<CoreTensor> tensors)
    {
        foreach (var tensor in tensors) _ops.Free(tensor);
    }

    public void Dispose() => _blocks.Dispose();
}
