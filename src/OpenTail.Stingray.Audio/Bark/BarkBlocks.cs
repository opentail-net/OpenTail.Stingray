using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>One pre-norm block: LayerNorm (the fine model's have a bias), fused QKV, output projection, LayerNorm, MLP. No matrix has a bias.</summary>
internal sealed class BarkBlock
{
    public required float[] Norm1, Norm2;      // [768]
    public float[]? Norm1Bias, Norm2Bias;      // [768]
    public required DenseMatrix AttProj;       // [2304 * 768]
    public required DenseMatrix OutProj;       // [768 * 768]
    public required DenseMatrix MlpIn;         // [3072 * 768]
    public required DenseMatrix MlpOut;        // [768 * 3072]
}

/// <summary>The blocks over many rows at once: the causal stages' prompts (<see cref="BarkCausalGpt"/>) and the fine stage's windows (<see cref="BarkFineModel"/>).</summary>
internal static class BarkBlocks
{
    /// <summary>
    /// Runs <paramref name="x"/> [rows, 768] through the blocks and returns the rows from <paramref name="from"/> on, before the final norm. The earlier rows are not worked out in the
    /// last block, where they only serve as keys and values. With a <paramref name="cache"/>, which must be empty, the attention is causal and the keys and values are kept in it.
    /// </summary>
    public static float[] Run(BarkBlock[] blocks, float[] x, int rows, int from, HeadKvCache[]? cache)
    {
        const int D = BarkArchitecture.Hidden, Mlp = BarkArchitecture.MlpHidden;
        // One set of buffers for all blocks: fresh ones would be 45 MB a block for a full window.
        float[] h = new float[rows * D], qkv = new float[rows * 3 * D], added = new float[rows * D], mlp = new float[rows * Mlp];
        for (int l = 0; l < blocks.Length; l++)
        {
            BarkBlock b = blocks[l];
            int first = l == blocks.Length - 1 ? from : 0, n = rows - first;
            LayerNormRows(x, rows, b.Norm1, b.Norm1Bias, h);
            b.AttProj.ApplyRows(h, qkv, rows);
            if (cache is not null)
                for (int i = 0; i < rows; i++) cache[l].Append(qkv.AsSpan(i * 3 * D + D, D), qkv.AsSpan(i * 3 * D + 2 * D, D));
            Attend(qkv, rows, first, h, causal: cache is not null);
            b.OutProj.ApplyRows(h, added, n);
            if (first > 0) x = x[(first * D)..];
            Add(x, added, n * D);

            LayerNormRows(x, n, b.Norm2, b.Norm2Bias, h);
            b.MlpIn.ApplyRows(h, mlp, n);
            Parallel.For(0, n, i => ErfGelu.InPlace(mlp.AsSpan(i * Mlp, Mlp)));
            b.MlpOut.ApplyRows(mlp, added, n);
            Add(x, added, n * D);
        }
        return x;
    }

    /// <summary>
    /// Multi-head attention of the rows from <paramref name="first"/> on over all of them. <paramref name="qkv"/> is [rows, 3 * 768] (query, key, value of each position). With
    /// <paramref name="causal"/>, position i sees positions 0 to i.
    /// </summary>
    internal static void Attend(float[] qkv, int rows, int first, float[] output, bool causal)
    {
        const int D = BarkArchitecture.Hidden;
        PackedAttention.Run(qkv.AsSpan(first * 3 * D), qkv.AsSpan(D), qkv.AsSpan(2 * D), output, rows - first, rows, BarkArchitecture.Heads, BarkArchitecture.HeadDim,
            range: causal ? i => (0, first + i + 1) : null, stride: 3 * D);
    }

    private static void Add(float[] x, float[] y, int length) => TensorPrimitives.Add(x.AsSpan(0, length), y.AsSpan(0, length), x);

    /// <summary>LayerNorm over each row of a [rows, 768] block.</summary>
    internal static void LayerNormRows(float[] x, int rows, float[] weight, float[]? bias, float[] output)
    {
        const int D = BarkArchitecture.Hidden;
        Parallel.For(0, rows, i => LayerNorm(x.AsSpan(i * D, D), weight, bias, output.AsSpan(i * D, D)));
    }

    /// <summary>
    /// LayerNorm over one vector with an optional bias, eps 1e-5. Mean and variance in double, as both Bark models need for the reference's numbers.
    /// </summary>
    internal static void LayerNorm(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, Span<float> y)
    {
        double mean = 0;
        for (int i = 0; i < x.Length; i++) mean += x[i];
        mean /= x.Length;
        double variance = 0;
        for (int i = 0; i < x.Length; i++) { double d = x[i] - mean; variance += d * d; }
        variance /= x.Length;
        float inv = (float)(1.0 / Math.Sqrt(variance + BarkArchitecture.LayerNormEps));
        if (bias.IsEmpty)
            for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i];
        else
            for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i] + bias[i];
    }
}
