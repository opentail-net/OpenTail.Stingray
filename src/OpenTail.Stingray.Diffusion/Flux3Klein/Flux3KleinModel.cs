using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>A picture to follow: its latent tokens [Height * Width, Channels], in row order.</summary>
public sealed record Flux3KleinReference(float[] Tokens, int Height, int Width);

/// <summary>
/// One kind of rows: the picture being drawn ("image"), a picture to follow ("image_cond") or the text ("txt"). Its rows are
/// [Start, Start + Rows) of the joined rows. <see cref="Hidden"/> is its own rows before the joint blocks; <see cref="Cos"/> and
/// <see cref="Sin"/> are its rotary tables.
/// </summary>
internal sealed record Flux3KleinMode(string Name, string EarlyStem, int Start, int Rows, float[] Hidden, float[] Cos, float[] Sin);

/// <summary>
/// FLUX.3 Klein transformer, text to picture, on the processor or with its blocks on a graphics device. Three kinds of rows: the
/// picture (its own early blocks, then joint), pictures to follow (the same, with their own weights), and the text. The joint blocks
/// run over all of them in that order; a modulation of each kind is shared by all blocks of its stage.
/// Weights stay as the file stores them. Reference: Black Forest Labs' flux3/dit.py (Apache-2.0); no biases anywhere.
/// </summary>
public sealed class Flux3KleinModel : IDisposable
{
    private readonly Flux3KleinParams _p;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly IWeightLoader _weights;
    private readonly IComputeBackend? _device;
    private readonly Flux3KleinTurbo? _turbo;

    /// <summary>The turbo add-on's pairs, read once for the processor (the device reads its own copies).</summary>
    private readonly Dictionary<string, (float[] A, float[] B)> _pairs = new(StringComparer.Ordinal);
    private Flux3KleinGpuBlocks? _gpuBlocks;

    /// <param name="device">Runs the blocks of every step there when their weights fit.</param>
    /// <param name="turbo">The turbo add-on, if any. Its pairs must be the model's matrices, with the same sizes.</param>
    public Flux3KleinModel(IWeightLoader weights, Flux3KleinParams? parameters = null, IComputeBackend? device = null, Flux3KleinTurbo? turbo = null)
    {
        _p = parameters ?? Flux3KleinParams.FromWeights(weights);
        _p.Validate();
        turbo?.Check(TurboMatrices(_p));
        _turbo = turbo;
        _weights = weights;
        _device = Flux3KleinGpuBlocks.FitsOn(device, weights, _p) ? device : null;
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
    }

    /// <summary>The names before the number of each early block, for the picture, the pictures to follow and the text.</summary>
    internal const string ImageStem = "content_mode_blocks.image.", ImageCondStem = "content_mode_blocks.image_cond.", TextStem = "txt_mode_blocks.";

    /// <summary>Every block's name: the early blocks of each kind of rows, then the joint ones.</summary>
    internal static IEnumerable<string> BlockNames(Flux3KleinParams p) =>
        new[] { ImageStem, ImageCondStem, TextStem }.SelectMany(stem => Enumerable.Range(0, p.EarlyBlocks).Select(i => stem + i))
            .Concat(Enumerable.Range(0, p.SingleBlocks).Select(i => $"single_blocks.{i}"));

    /// <summary>One block's six matrices: name, rows (out) and columns (in).</summary>
    internal static IEnumerable<(string Name, int Rows, int Cols)> BlockMatrices(string block, Flux3KleinParams p)
    {
        int d = p.HiddenSize, mlp = p.MlpHidden;
        yield return ($"{block}.q_proj.weight", d, d);
        yield return ($"{block}.k_proj.weight", d, d);
        yield return ($"{block}.v_proj.weight", d, d);
        yield return ($"{block}.attn_out.weight", d, d);
        yield return ($"{block}.mlp_in.weight", 2 * mlp, d);
        yield return ($"{block}.mlp_out.weight", d, mlp);
    }

    /// <summary>
    /// The matrices the turbo add-on changes: the picture's emb_in, its two modulations and its last modulation, its early blocks, and the
    /// joint blocks (for all rows). The add-on must have a pair for each of them.
    /// </summary>
    internal static IEnumerable<(string Name, int Rows, int Cols)> TurboMatrices(Flux3KleinParams p)
    {
        yield return ("emb_in.image.weight", p.HiddenSize, p.Channels);
        yield return ("early_stream_modulations.image.lin.weight", 3 * p.HiddenSize, p.HiddenSize);
        yield return ("single_stream_modulations.image.lin.weight", 3 * p.HiddenSize, p.HiddenSize);
        yield return ("final_layer.image.adaLN_modulation.1.weight", 2 * p.HiddenSize, p.HiddenSize);
        foreach (string block in Enumerable.Range(0, p.EarlyBlocks).Select(i => ImageStem + i))
            foreach (var matrix in BlockMatrices(block, p)) yield return matrix;
        foreach (string block in Enumerable.Range(0, p.SingleBlocks).Select(i => $"single_blocks.{i}"))
            foreach (var matrix in BlockMatrices(block, p)) yield return matrix;
    }

    public Flux3KleinParams Params => _p;
    public bool RunsOnDevice => _device is not null;

    /// <summary>
    /// The prompt's part of the transformer, which depends on neither time nor step: the text input layer.
    /// </summary>
    /// <param name="states">[rows, TextDim] from the text encoder.</param>
    /// <returns>[rows, hidden].</returns>
    public float[] ProjectText(float[] states)
    {
        if (states.Length == 0 || states.Length % _p.TextDim != 0)
            throw new ArgumentException($"The text has {states.Length} values, not a multiple of {_p.TextDim}.", nameof(states));
        return Linear("txt_in.weight", states, states.Length / _p.TextDim, _p.TextDim, _p.HiddenSize);
    }

    /// <summary>One velocity prediction.</summary>
    /// <param name="latent">Noisy latent, [height * width, Channels] in row order (tokens, not planes).</param>
    /// <param name="height">Latent tokens down the picture.</param>
    /// <param name="width">Latent tokens across the picture.</param>
    /// <param name="t">Noise level of this step. The picture uses it; the text and the pictures to follow use 0.</param>
    /// <param name="next">The next noise level. Only used when the file has a flow map.</param>
    /// <param name="text">The prompt as <see cref="ProjectText"/> returns it: the same at every step, and not changed here.</param>
    /// <param name="references">Pictures to follow, which are not changed.</param>
    /// <returns>Velocity [height * width, Channels] in the same layout as <paramref name="latent"/>.</returns>
    /// <param name="lastLayer">Replaces <c>final_layer.image.linear</c> for this step, as the turbo add-on's fused last layer: [Channels, hidden].</param>
    public float[] Forward(float[] latent, int height, int width, float t, float next, float[] text, IReadOnlyList<Flux3KleinReference>? references = null,
        float[]? lastLayer = null)
    {
        int c = _p.Channels, d = _p.HiddenSize, nImg = height * width;
        if (height <= 0 || width <= 0 || latent.Length != nImg * c)
            throw new ArgumentException($"Latent has {latent.Length} values, expected {nImg} tokens of {c}.", nameof(latent));
        if (text.Length == 0 || text.Length % d != 0)
            throw new ArgumentException($"The text has {text.Length} values, not a multiple of {d}.", nameof(text));
        IReadOnlyList<Flux3KleinReference> pictures = references ?? Array.Empty<Flux3KleinReference>();
        foreach (var picture in pictures)
            if (picture.Height <= 0 || picture.Width <= 0 || picture.Tokens.Length != picture.Height * picture.Width * c)
                throw new ArgumentException($"A picture to follow has {picture.Tokens.Length} values, expected {picture.Height} x {picture.Width} tokens of {c}.", nameof(references));

        // The modes, in the order of the joined rows: the picture, the pictures to follow, the text.
        var modes = new List<Flux3KleinMode>();
        int start = 0;
        void Add(string name, string stem, float[] hidden, float[] positions)
        {
            int rows = hidden.Length / d;
            var (cos, sin) = QwenImage21RoPE.Build(positions, _p.AxesDim, _p.RopeTheta);
            modes.Add(new Flux3KleinMode(name, stem, start, rows, hidden, cos, sin));
            start += rows;
        }
        Add("image", ImageStem, Linear("emb_in.image.weight", latent, nImg, c, d), GridPositions(height, width, 0f));
        if (pictures.Count > 0)
        {
            var tokens = pictures.SelectMany(picture => picture.Tokens).ToArray();
            int refRows = tokens.Length / c;
            var positions = new List<float>(refRows * 4);
            for (int i = 0; i < pictures.Count; i++)
                positions.AddRange(GridPositions(pictures[i].Height, pictures[i].Width, -(1f + i)));
            Add("image_cond", ImageCondStem, Linear("emb_in.image_cond.weight", tokens, refRows, c, d), positions.ToArray());
        }
        // A copy: the blocks on the processor change their rows in place, and the caller gives the same text at every step.
        Add("txt", TextStem, (float[])text.Clone(), TextPositions(text.Length / d));

        // Time: the picture has the level, the others zero; the flow map adds the next level to all of them.
        float[]? refTime = _p.FlowMap ? TimeEmbedding("ref_time_in", next) : null;
        var vecs = new float[modes.Count][];
        for (int m = 0; m < modes.Count; m++)
        {
            vecs[m] = TimeEmbedding("time_in", modes[m].Name == "image" ? t : 0f);
            if (refTime is not null) TensorPrimitives.Add(vecs[m], refTime, vecs[m]);
        }
        var early = new float[modes.Count][];
        var single = new float[modes.Count][];
        for (int m = 0; m < modes.Count; m++)
        {
            early[m] = Modulation("early", modes[m].Name, vecs[m]);
            single[m] = Modulation("single", modes[m].Name, vecs[m]);
        }

        float[] joint;
        if (_device is not null)
        {
            _gpuBlocks ??= new Flux3KleinGpuBlocks(_device, _weights, _p, _turbo, [.. modes.Select(mode => mode.EarlyStem)]);
            joint = _gpuBlocks.Run(modes, early, single);
        }
        else
        {
            joint = RunOnProcessor(modes, early, single);
        }

        // The last layer is modulated from the picture's time embedding, and reads the picture's rows only.
        var final = (float[])vecs[0].Clone();
        DiffusionOps.SiluInPlace(final);
        final = Linear("final_layer.image.adaLN_modulation.1.weight", final, 1, d, 2 * d);
        var normed = joint.AsSpan(0, nImg * d).ToArray();
        DiffusionOps.LayerNormNoAffine(normed, d, _p.Eps);
        var modulated = DiffusionOps.ModulateRows(normed, nImg, d, final.AsSpan(0, d), final.AsSpan(d, d));
        if (lastLayer is not null)
        {
            if (lastLayer.Length != c * d)
                throw new ArgumentException($"The last layer has {lastLayer.Length} values, expected {c} x {d}.", nameof(lastLayer));
            return DiffusionOps.Linear(modulated, lastLayer, null, nImg, d, c);
        }
        return Linear("final_layer.image.linear.weight", modulated, nImg, d, c);
    }

    /// <summary>The blocks on the processor: each kind of rows through its early blocks, then all rows through the joint ones.</summary>
    private float[] RunOnProcessor(IReadOnlyList<Flux3KleinMode> modes, float[][] early, float[][] single)
    {
        int d = _p.HiddenSize;
        for (int i = 0; i < _p.EarlyBlocks; i++)
            for (int m = 0; m < modes.Count; m++)
            {
                var mode = modes[m];
                Block($"{mode.EarlyStem}{i}", mode.Hidden, mode.Rows, mode.Cos, mode.Sin, [new Stage(0, mode.Rows, early[m])]);
            }

        int total = modes.Sum(mode => mode.Rows);
        var joint = new float[total * d];
        var jointCos = new float[total * _p.HeadDim / 2];
        var jointSin = new float[jointCos.Length];
        var stages = new Stage[modes.Count];
        for (int m = 0; m < modes.Count; m++)
        {
            var mode = modes[m];
            mode.Hidden.CopyTo(joint.AsSpan(mode.Start * d));
            mode.Cos.CopyTo(jointCos.AsSpan(mode.Start * _p.HeadDim / 2));
            mode.Sin.CopyTo(jointSin.AsSpan(mode.Start * _p.HeadDim / 2));
            stages[m] = new Stage(mode.Start, mode.Rows, single[m]);
        }
        for (int i = 0; i < _p.SingleBlocks; i++)
            joint = Block($"single_blocks.{i}", joint, total, jointCos, jointSin, stages);
        return joint;
    }

    /// <summary>One stage's modulation of one kind of rows: shift, scale and gate, each of the hidden size, from the rows' time vector.</summary>
    /// <param name="Start">The first row of the kind, in the rows the block runs on.</param>
    /// <param name="Rows">How many rows the modulation covers.</param>
    /// <param name="Mod">Shift, scale, gate.</param>
    private readonly record struct Stage(int Start, int Rows, float[] Mod);

    /// <summary>
    /// One block on the processor: attention and the gated MLP read the same modulated normalisation, and their sum is gated once.
    /// Updates <paramref name="x"/> in place and returns it.
    /// </summary>
    private float[] Block(string p, float[] x, int rows, float[] cos, float[] sin, IReadOnlyList<Stage> stages)
    {
        int d = _p.HiddenSize, heads = _p.NumHeads, headDim = _p.HeadDim, mlp = _p.MlpHidden;
        var normed = (float[])x.Clone();
        DiffusionOps.LayerNormNoAffine(normed, d, _p.Eps);
        var modulated = new float[x.Length];
        foreach (var s in stages)
            DiffusionOps.ModulateRows(normed.AsSpan(s.Start * d, s.Rows * d), modulated.AsSpan(s.Start * d, s.Rows * d), s.Rows, d,
                s.Mod.AsSpan(0, d), s.Mod.AsSpan(d, d));

        var q = Linear(p + ".q_proj.weight", modulated, rows, d, d);
        var k = Linear(p + ".k_proj.weight", modulated, rows, d, d);
        var v = Linear(p + ".v_proj.weight", modulated, rows, d, d);
        // The stored norm scale is used as it is; no "+ 1" here.
        DiffusionOps.RmsNorm(q, _reader.Get(p + ".norm.query_norm.scale"), headDim, _p.Eps);
        DiffusionOps.RmsNorm(k, _reader.Get(p + ".norm.key_norm.scale"), headDim, _p.Eps);
        QwenImage21RoPE.Apply(q, cos, sin, rows, heads, headDim);
        QwenImage21RoPE.Apply(k, cos, sin, rows, heads, headDim);
        var attention = new float[rows * d];
        DiffusionOps.MultiHeadAttention(q, k, v, attention, rows, rows, heads, headDim);
        var attnOut = Linear(p + ".attn_out.weight", attention, rows, d, d);

        // mlp_in is one matrix: the first mlp outputs of each row are the gate, the next are the value.
        var gateUp = Linear(p + ".mlp_in.weight", modulated, rows, d, 2 * mlp);
        var act = new float[rows * mlp];
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < mlp; i++)
                act[r * mlp + i] = DiffusionOps.Silu(gateUp[r * 2 * mlp + i]) * gateUp[r * 2 * mlp + mlp + i];
        var mlpOut = Linear(p + ".mlp_out.weight", act, rows, mlp, d);

        TensorPrimitives.Add(attnOut, mlpOut, attnOut);
        foreach (var s in stages)
            DiffusionOps.ApplyGatedResidualRows(x.AsSpan(s.Start * d, s.Rows * d), attnOut.AsSpan(s.Start * d, s.Rows * d), s.Rows, d, s.Mod.AsSpan(2 * d, d));
        return x;
    }

    /// <summary>Shift, scale and gate of one stage for one kind of rows: [3 x hidden] from the silu of its time vector.</summary>
    private float[] Modulation(string stage, string name, float[] vec)
    {
        var activated = (float[])vec.Clone();
        DiffusionOps.SiluInPlace(activated);
        return Linear($"{stage}_stream_modulations.{name}.lin.weight", activated, 1, _p.HiddenSize, 3 * _p.HiddenSize);
    }

    /// <summary>The time embedding: a sinusoid of 1000 t (cosines first) through two linear layers with a SiLU between.</summary>
    private float[] TimeEmbedding(string name, float t)
    {
        int d = _p.HiddenSize;
        var sinusoid = DiffusionOps.SinusoidalTimestepEmbedding(t * 1000f, _p.TimeSinusoidDim, 10000f, flipSinToCos: true);
        var h = Linear(name + ".in_layer.weight", sinusoid, 1, _p.TimeSinusoidDim, d);
        DiffusionOps.SiluInPlace(h);
        return Linear(name + ".out_layer.weight", h, 1, d, d);
    }

    /// <summary>[height * width * 4] positions: (0, row / 2, column / 2, <paramref name="index"/>), in row order.</summary>
    private static float[] GridPositions(int height, int width, float index)
    {
        var positions = new float[height * width * 4];
        for (int r = 0, i = 0; r < height; r++)
            for (int col = 0; col < width; col++, i += 4)
            {
                positions[i + 1] = r * 0.5f;
                positions[i + 2] = col * 0.5f;
                positions[i + 3] = index;
            }
        return positions;
    }

    /// <summary>[count * 4] positions of the text: (0, 0, 0, row).</summary>
    private static float[] TextPositions(int count)
    {
        var positions = new float[count * 4];
        for (int i = 0; i < count; i++) positions[i * 4 + 3] = i;
        return positions;
    }

    // Activations stay in FP32: the int8 ones are too coarse for diffusion modulation.
    private float[] Linear(string name, float[] x, int n, int inDim, int outDim)
    {
        var y = _linear.Linear(name, x, default, n, inDim, outDim, allowQ8: false);
        if (_turbo is null || !_turbo.Contains(name)) return y;
        if (!_pairs.TryGetValue(name, out var pair)) _pairs[name] = pair = _turbo.ReadPair(name);
        // The packed weights stay as they are; the pair's change is added: y += B (A x).
        var down = DiffusionOps.Linear(x, pair.A, null, n, inDim, Flux3KleinTurbo.Rank);
        TensorPrimitives.Add(y, DiffusionOps.Linear(down, pair.B, null, n, Flux3KleinTurbo.Rank, outDim), y);
        return y;
    }

    public void Dispose()
    {
        _gpuBlocks?.Dispose();
        _linear.Dispose();
        _reader.Clear();
    }
}
