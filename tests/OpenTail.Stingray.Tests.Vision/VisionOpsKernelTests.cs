using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

/// <summary>The helpers every picture encoder shares, against their plain definitions. No checkpoint.</summary>
public sealed unsafe class VisionOpsKernelTests
{
    private static float[] Noise(int n, int seed)
    {
        var r = new Random(seed);
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(r.NextDouble() * 6 - 3);
        return x;
    }

    private static void Close(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= 1e-4f * (1 + MathF.Abs(expected[i])), $"{i}: expected {expected[i]}, got {actual[i]}");
    }

    [Fact]
    public void PatchEmbed_IsTheConvolutionPlusBiasAndPositions()
    {
        const int patch = 3, across = 5, down = 4, width = across * patch, height = down * patch, embd = 7, inDim = 3 * patch * patch;
        float[] chw = Noise(3 * width * height, 1), w = Noise(embd * inDim, 2), bias = Noise(embd, 3), positions = Noise((across * down + 1) * embd, 4);
        const int first = 1, limit = 11;
        var expected = new float[(first + across * down) * embd];
        for (int i = 0; i < across * down; i++)
            for (int d = 0; d < embd; d++)
            {
                float sum = bias[d] + (i < limit ? positions[(first + i) * embd + d] : 0f);
                for (int c = 0; c < 3; c++)
                    for (int y = 0; y < patch; y++)
                        for (int x = 0; x < patch; x++)
                            sum += chw[c * width * height + (i / across * patch + y) * width + i % across * patch + x] * w[d * inDim + (c * patch + y) * patch + x];
                expected[(first + i) * embd + d] = sum;
            }

        var output = new float[expected.Length];
        VisionOps.PatchEmbed(chw, width, height, patch, w, bias, embd, output, first, positions, first, limit);
        Close(expected, output);

        VisionOps.PatchEmbed(chw, width, height, patch, w, bias, embd, output, first, positions, first, limit, add: true);
        for (int i = 0; i < expected.Length; i++) expected[i] *= 2;
        Close(expected, output);

        VisionOps.PatchEmbed(chw, width, height, patch, [], null, embd, output); // no weight: nothing to do
        Close(expected, output);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(4096)]
    [InlineData(50_003)]
    public void Activations_MatchTheirFormulas(int n)
    {
        float[] x = Noise(n, 5), up = Noise(n, 6);
        x[0] = 40; x[1] = -40; x[2] = 0;
        float[] Run(Action<float[]> f) { var y = (float[])x.Clone(); f(y); return y; }

        Close(x.Select(v => 0.5f * v * (1 + MathF.Tanh(MathF.Sqrt(2 / MathF.PI) * (v + 0.044715f * v * v * v)))).ToArray(), Run(y => VisionOps.Gelu(y)));
        Close(x.Select(v => v / (1 + MathF.Exp(-1.702f * v))).ToArray(), Run(y => VisionOps.QuickGelu(y)));
        Close(x.Select(v => v / (1 + MathF.Exp(-v))).ToArray(), Run(y => VisionOps.Silu(y)));
        Close(x.Select((v, i) => v / (1 + MathF.Exp(-v)) * up[i]).ToArray(), Run(y => VisionOps.SiluGate(y, up, y)));
        var product = (float[])up.Clone();
        Run(y => VisionOps.SiluGate(y, product, product)); // some encoders keep the result where the up projection was
        Close(x.Select((v, i) => v / (1 + MathF.Exp(-v)) * up[i]).ToArray(), product);
    }

    /// <summary>Attention by its definition, for the keys <paramref name="sees"/> allows.</summary>
    private static float[] Attend(float[] q, float[] k, float[] v, int nq, int nk, int heads, int kvHeads, int headDim, Func<int, int, bool> sees)
    {
        var output = new float[nq * heads * headDim];
        for (int i = 0; i < nq; i++)
            for (int h = 0; h < heads; h++)
            {
                int kv = h / (heads / kvHeads), kvDim = kvHeads * headDim;
                var weight = new double[nk];
                for (int j = 0; j < nk; j++)
                {
                    if (!sees(i, j)) continue;
                    double dot = 0;
                    for (int d = 0; d < headDim; d++) dot += (double)q[(i * heads + h) * headDim + d] * k[j * kvDim + kv * headDim + d];
                    weight[j] = Math.Exp(dot / Math.Sqrt(headDim));
                }
                double sum = weight.Sum();
                for (int j = 0; j < nk; j++)
                    for (int d = 0; d < headDim; d++) output[(i * heads + h) * headDim + d] += (float)(weight[j] / sum * v[j * kvDim + kv * headDim + d]);
            }
        return output;
    }

    [Fact]
    public void WindowedAttentions_SeeTheirWindowOnly()
    {
        // 9 x 7 patches in windows of 4 x 4, so windows are interleaved and of different sizes; two heads share a key head.
        const int across = 9, down = 7, n = across * down, heads = 4, kvHeads = 2, headDim = 5;
        int[] window = Enumerable.Range(0, n).Select(i => i / across / 4 * 3 + i % across / 4).ToArray();
        float[] q = Noise(n * heads * headDim, 1), k = Noise(n * kvHeads * headDim, 2), v = Noise(n * kvHeads * headDim, 3);
        var output = new float[q.Length];
        VisionOps.AttentionGqaWindowed(q, k, v, n, heads, kvHeads, headDim, output, window);
        Close(Attend(q, k, v, n, n, heads, kvHeads, headDim, (i, j) => window[i] == window[j]), output);

        const int windows = 6, qLen = 3, kvLen = 8;
        q = Noise(windows * qLen * heads * headDim, 4); k = Noise(windows * kvLen * heads * headDim, 5); v = Noise(k.Length, 6);
        output = new float[q.Length];
        VisionOps.WindowedAttention(q, k, v, windows, qLen, kvLen, heads, headDim, output);
        Close(Attend(q, k, v, windows * qLen, windows * kvLen, heads, heads, headDim, (i, j) => i / qLen == j / kvLen), output);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(70)]
    public void PlainMultiply_IsTheMatrixProductPlusBias(int tokens)
    {
        const int inDim = 37, outDim = 41;
        float[] x = Noise(tokens * inDim, 1), w = Noise(outDim * inDim, 2), b = Noise(outDim, 3);
        var expected = new float[tokens * outDim];
        for (int t = 0; t < tokens; t++)
            for (int o = 0; o < outDim; o++)
            {
                double sum = b[o];
                for (int i = 0; i < inDim; i++) sum += (double)x[t * inDim + i] * w[o * inDim + i];
                expected[t * outDim + o] = (float)sum;
            }
        var output = new float[expected.Length];
        fixed (float* pb = b) VisionOps.MatVec(x, w, pb, tokens, inDim, outDim, output);
        Close(expected, output);
    }

    [Fact]
    public void BicubicPositions_FollowTheGrid()
    {
        const int side = 6, embd = 5;
        float[] table = Noise(side * side * embd, 4);
        Assert.Same(table, VisionOps.ResizePositionEmbeddingsBicubic(table, embd, side, side));

        // Twice as wide, half as high. The cubic with a = -0.75 at a distance from the wanted place, half-pixel centres, borders repeated.
        const int width = 12, height = 3;
        static double Cubic(double d) => (d = Math.Abs(d)) <= 1 ? (1.25 * d - 2.25) * d * d + 1 : d < 2 ? ((-0.75 * d + 3.75) * d - 6) * d + 3 : 0;
        var expected = new float[width * height * embd];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int d = 0; d < embd; d++)
                {
                    double px = (x + 0.5) * side / width - 0.5, py = (y + 0.5) * side / height - 0.5, sum = 0;
                    for (int sy = -3; sy < side + 3; sy++)
                        for (int sx = -3; sx < side + 3; sx++)
                            sum += Cubic(sy - py) * Cubic(sx - px) * table[(Math.Clamp(sy, 0, side - 1) * side + Math.Clamp(sx, 0, side - 1)) * embd + d];
                    expected[(y * width + x) * embd + d] = (float)sum;
                }
        Close(expected, VisionOps.ResizePositionEmbeddingsBicubic(table, embd, width, height));
    }

    [Fact]
    public void Norms_MatchTheirFormulas()
    {
        const int rows = 9, dim = 37;
        float[] x = Noise(rows * dim, 7), w = Noise(dim, 8), b = Noise(dim, 9);
        float[] layer = new float[x.Length], rms = new float[x.Length];
        for (int r = 0; r < rows; r++)
        {
            var row = x.Skip(r * dim).Take(dim).ToArray();
            double mean = row.Average(v => (double)v), variance = row.Average(v => (v - mean) * (v - mean)), square = row.Average(v => (double)v * v);
            for (int d = 0; d < dim; d++)
            {
                layer[r * dim + d] = (float)((row[d] - mean) / Math.Sqrt(variance + 1e-5)) * w[d] + b[d];
                rms[r * dim + d] = (float)(row[d] / Math.Sqrt(square + 1e-5)) * w[d];
            }
        }
        fixed (float* pw = w, pb = b)
        {
            var y = (float[])x.Clone();
            VisionOps.LayerNorm(y, rows, dim, pw, pb, 1e-5f);
            Close(layer, y);
            y = (float[])x.Clone();
            VisionOps.RmsNorm(y, rows, dim, pw, 1e-5f);
            Close(rms, y);
        }
    }
}
