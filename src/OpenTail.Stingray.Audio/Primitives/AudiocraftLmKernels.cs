namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>Weights of one audiocraft LM decoder layer (MusicGen, AudioGen): pre-norm self-attention, cross-attention
/// over the text encoder, and a bias-free GELU FFN.</summary>
internal sealed class AudiocraftLmLayer
{
    public required DenseMatrix SelfQ { get; init; }
    public required DenseMatrix SelfK { get; init; }
    public required DenseMatrix SelfV { get; init; }
    public required DenseMatrix SelfO { get; init; }
    public required float[] SelfNormWeight { get; init; }
    public required float[] SelfNormBias { get; init; }
    public required DenseMatrix CrossQ { get; init; }
    public required DenseMatrix CrossK { get; init; }
    public required DenseMatrix CrossV { get; init; }
    public required DenseMatrix CrossO { get; init; }
    public required float[] CrossNormWeight { get; init; }
    public required float[] CrossNormBias { get; init; }
    public required DenseMatrix Fc1 { get; init; }
    public required DenseMatrix Fc2 { get; init; }
    public required float[] FfnNormWeight { get; init; }
    public required float[] FfnNormBias { get; init; }
}

/// <summary>An audiocraft LM decoder: dimensions, layers, token tables, output norm and heads, the text-to-decoder
/// projection, and how the model adds its position term (MusicGen: a learned table; AudioGen: cos/sin).</summary>
internal sealed class AudiocraftLmModel
{
    /// <summary>Environment switch for the precision of the matrices: <c>1</c> means Q8_0, <c>16</c> 16-bit floats and <c>0</c> float32; unset or any other value means the default of <see cref="Precision"/>.</summary>
    public const string PrecisionEnvironmentVariable = "STINGRAY_AUDIOCRAFT_Q8";

    public static DensePrecision Precision => DenseMatrix.PrecisionFrom(PrecisionEnvironmentVariable, DensePrecision.Q8);

    public required int Hidden { get; init; }
    public required int NumHeads { get; init; }
    public required int HeadDim { get; init; }
    public required int FfnDim { get; init; }
    public required int TextDim { get; init; }
    public required int CodebookSize { get; init; }
    public required AudiocraftLmLayer[] Layers { get; init; }
    public required float[][] EmbedTokens { get; init; }
    public required float[] OutNormWeight { get; init; }
    public required float[] OutNormBias { get; init; }
    public required DenseMatrix[] LmHeads { get; init; }
    public required DenseMatrix TextProj { get; init; }
    public required float[] TextProjBias { get; init; }
    public int Codebooks => EmbedTokens.Length;
    /// <summary>Adds the position term for <c>position</c> to a summed token embedding in place.</summary>
    public required Action<float[], int> AddPosition { get; init; }
}

/// <summary>Per-sequence decoder state: self-attention K/V per layer (grown each step), the cross-attention K/V computed
/// once from the text encoder, and the next position.</summary>
public class AudiocraftLmKvCache
{
    internal HeadKvCache?[] Self { get; }
    internal HeadKvCache[]? Cross { get; set; }
    public int CrossLen { get; set; }
    public int Position { get; set; } // next absolute position to embed (== number of self-attn steps so far)

    public AudiocraftLmKvCache(int numLayers)
    {
        Self = new HeadKvCache?[numLayers];
    }
}

/// <summary>
/// The audiocraft LM decoder step shared by <see cref="MusicGen.MusicGenTransformer"/> and
/// <see cref="AudioGen.AudioGenTransformer"/>, whose layer math is identical. <see cref="StepBatch"/> runs several
/// sequences sharing the token column and position (CFG's conditional and unconditional branches) through every
/// projection as one B-row matmul, so the weights stream once per step; each sequence attends over its own cache. A
/// B = 1 call is the single-sequence step, with the same per-row arithmetic.
/// </summary>
internal static class AudiocraftLmKernels
{
    /// <summary>Projects the text encoder output to the decoder width, then through each layer's cross K/V -- once per
    /// generation, reused every step.</summary>
    public static void PrepareCrossAttention(AudiocraftLmModel m, float[][] encoderHiddenStates, AudiocraftLmKvCache cache)
    {
        int rows = encoderHiddenStates.Length, hidden = m.Hidden;
        float[] text = [.. encoderHiddenStates.SelectMany(row => row)];
        float[] states = new float[rows * hidden], k = new float[states.Length], v = new float[states.Length];
        m.TextProj.ApplyRows(text, states, rows);
        for (int i = 0; i < rows; i++)
        {
            var row = states.AsSpan(i * hidden, hidden);
            TensorPrimitives.Add(row, m.TextProjBias, row);
        }

        cache.Cross = new HeadKvCache[m.Layers.Length];
        cache.CrossLen = rows;
        for (int l = 0; l < m.Layers.Length; l++)
        {
            m.Layers[l].CrossK.ApplyRows(states, k, rows);
            m.Layers[l].CrossV.ApplyRows(states, v, rows);
            var cross = cache.Cross[l] = new HeadKvCache(m.NumHeads, m.HeadDim, rows);
            for (int i = 0; i < rows; i++) cross.Append(k.AsSpan(i * hidden, hidden), v.AsSpan(i * hidden, hidden));
        }
    }

    /// <summary>One decode step for <paramref name="caches"/>.Length sequences sharing <paramref name="tokenColumn"/> and
    /// position. Returns <c>[sequence][codebook][CodebookSize]</c>.</summary>
    public static float[][][] StepBatch(AudiocraftLmModel m, int[] tokenColumn, AudiocraftLmKvCache[] caches)
    {
        using var writing = SimdKernels.ForWriting(); // the threads stay awake between the steps
        int hidden = m.Hidden, b = caches.Length, size = b * hidden;
        var x = new float[size];
        var first = x.AsSpan(0, hidden);
        for (int q = 0; q < m.Codebooks; q++) TensorPrimitives.Add(first, m.EmbedTokens[q].AsSpan(tokenColumn[q] * hidden, hidden), first);
        m.AddPosition(x, caches[0].Position);
        for (int i = 1; i < b; i++) first.CopyTo(x.AsSpan(i * hidden));

        float[] normed = new float[size], query = new float[size], key = new float[size], value = new float[size], context = new float[size], change = new float[size];
        var inner = new float[b * m.FfnDim];
        for (int l = 0; l < m.Layers.Length; l++)
        {
            AudiocraftLmLayer layer = m.Layers[l];
            LayerNormRows(x, normed, layer.SelfNormWeight, layer.SelfNormBias);
            layer.SelfQ.ApplyRows(normed, query, b);
            layer.SelfK.ApplyRows(normed, key, b);
            layer.SelfV.ApplyRows(normed, value, b);
            for (int i = 0; i < b; i++)
            {
                var self = caches[i].Self[l] ??= new HeadKvCache(m.NumHeads, m.HeadDim);
                self.Append(key.AsSpan(i * hidden, hidden), value.AsSpan(i * hidden, hidden));
                self.Attend(query, context, i * hidden);
            }
            layer.SelfO.ApplyRows(context, change, b);
            TensorPrimitives.Add(x, change, x);

            LayerNormRows(x, normed, layer.CrossNormWeight, layer.CrossNormBias);
            layer.CrossQ.ApplyRows(normed, query, b);
            for (int i = 0; i < b; i++) caches[i].Cross![l].Attend(query, context, i * hidden);
            layer.CrossO.ApplyRows(context, change, b);
            TensorPrimitives.Add(x, change, x);

            LayerNormRows(x, normed, layer.FfnNormWeight, layer.FfnNormBias);
            layer.Fc1.ApplyRows(normed, inner, b);
            ErfGelu.InPlace(inner); // exact erf GELU, both models' `activation: gelu`
            layer.Fc2.ApplyRows(inner, change, b);
            TensorPrimitives.Add(x, change, x);
        }

        LayerNormRows(x, normed, m.OutNormWeight, m.OutNormBias);
        float[][][] logits = [.. caches.Select(_ => new float[m.Codebooks][])];
        var scores = new float[b * m.CodebookSize];
        for (int q = 0; q < m.Codebooks; q++)
        {
            m.LmHeads[q].ApplyRows(normed, scores, b);
            for (int i = 0; i < b; i++) logits[i][q] = scores.AsSpan(i * m.CodebookSize, m.CodebookSize).ToArray();
        }

        foreach (var cache in caches) cache.Position++;
        return logits;
    }

    private static unsafe void LayerNormRows(float[] x, float[] y, float[] weight, float[] bias)
    {
        fixed (float* from = x, to = y, w = weight, b = bias)
            for (int at = 0; at < x.Length; at += weight.Length) SimdKernels.LayerNorm(to + at, from + at, w, b, weight.Length, 1e-5f);
    }
}
