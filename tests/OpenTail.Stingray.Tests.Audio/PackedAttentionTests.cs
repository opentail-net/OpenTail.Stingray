using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class PackedAttentionTests
{
    [Theory]
    [InlineData(5, 7, 2, 24, 2, 0, true)] // the scores changed before the softmax, as a position bias does
    [InlineData(130, 130, 4, 64, 2, 9, true)]
    [InlineData(5, 7, 2, 24, 2, 0)]      // fewer tokens than a panel, a head that does not fill one
    [InlineData(130, 130, 4, 64, 4, 0)]  // more queries than a block
    [InlineData(40, 33, 8, 128, 2, 0)]   // four heads to one key-value head
    [InlineData(330, 330, 2, 24, 1, 20)] // each query sees the 20 keys on either side of it
    [InlineData(20, 20, 2, 32, 2, 3)]
    [InlineData(1, 300, 4, 64, 4, 0)]    // one query, as in writing word by word: nothing is packed
    [InlineData(1, 45, 8, 24, 2, 0, true)]
    [InlineData(3, 50, 2, 20, 2, 2, true)]
    public void Matches_the_definition(int qSeq, int kvSeq, int heads, int headDim, int kvHeads, int window, bool biased = false)
    {
        var random = new Random(5);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        float[] q = Values(qSeq * heads * headDim), k = Values(kvSeq * kvHeads * headDim), v = Values(kvSeq * kvHeads * headDim);
        var actual = new float[q.Length];
        (int From, int To) Range(int i) => window == 0 ? (0, kvSeq) : (Math.Max(0, i - window), Math.Min(kvSeq, i + window + 1));
        static float Bias(int h, int t, int j) => h * 0.5f + MathF.Sin(t * 3 + j);
        void Edit(int h, int t, Span<float> scores)
        {
            (int from, int to) = Range(t);
            Assert.Equal(to - from, scores.Length);
            for (int i = 0; i < scores.Length; i++) scores[i] += Bias(h, t, from + i);
        }
        PackedAttention.Run(q, k, v, actual, qSeq, kvSeq, heads, headDim, kvHeads, range: window == 0 ? null : Range, edit: biased ? Edit : null);

        for (int t = 0; t < qSeq; t++)
            for (int h = 0; h < heads; h++)
            {
                int kv = h / (heads / kvHeads) * headDim, own = (t * heads + h) * headDim;
                var weights = new double[kvSeq];
                (int from, int to) = Range(t);
                for (int j = from; j < to; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < headDim; d++) dot += (double)q[own + d] * k[j * kvHeads * headDim + kv + d];
                    weights[j] = Math.Exp(dot / Math.Sqrt(headDim) + (biased ? Bias(h, t, j) : 0));
                }
                double sum = weights.Sum();
                for (int d = 0; d < headDim; d++)
                {
                    double expected = 0;
                    for (int j = 0; j < kvSeq; j++) expected += weights[j] / sum * v[j * kvHeads * headDim + kv + d];
                    Assert.Equal(expected, actual[own + d], 1e-5);
                }
            }
    }

    /// <summary>The search models keep Q, K and V side by side in one buffer.</summary>
    [Fact]
    public void Queries_keys_and_values_may_lie_side_by_side()
    {
        const int seq = 37, heads = 3, headDim = 20, dim = heads * headDim;
        var random = new Random(8);
        float[] fused = [.. Enumerable.Range(0, seq * 3 * dim).Select(_ => random.NextSingle() * 2 - 1)];
        float[] Part(int part) => [.. Enumerable.Range(0, seq).SelectMany(t => fused[((t * 3 + part) * dim)..((t * 3 + part + 1) * dim)])];
        float[] expected = new float[seq * dim], actual = new float[seq * dim];

        PackedAttention.Run(Part(0), Part(1), Part(2), expected, seq, seq, heads, headDim);
        PackedAttention.Run(fused, fused.AsSpan(dim), fused.AsSpan(2 * dim), actual, seq, seq, heads, headDim, stride: 3 * dim);

        Assert.Equal(expected, actual);
        Assert.Throws<ArgumentException>(() => PackedAttention.Run(fused, fused.AsSpan(2 * dim), fused.AsSpan(3 * dim), actual, seq, seq, heads, headDim, stride: 3 * dim));
    }

    /// <summary>VITS attention against the double loop it replaced (2026-12-23), window positions beyond both ends included.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(130)]
    public void Relative_positions_match_the_definition(int t)
    {
        const int dim = 12, heads = 2, headDim = dim / heads, window = 4;
        var random = new Random(3);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        float[] x = Values(dim * t), relK = Values((2 * window + 1) * headDim), relV = Values((2 * window + 1) * headDim);
        float[][] w = [.. Enumerable.Range(0, 4).Select(_ => Values(dim * dim))], b = [.. Enumerable.Range(0, 4).Select(_ => Values(dim))];
        double[] Project(double[] input, int n)
        {
            var y = new double[dim * t];
            for (int o = 0; o < dim; o++)
                for (int i = 0; i < t; i++)
                {
                    y[o * t + i] = b[n][o];
                    for (int d = 0; d < dim; d++) y[o * t + i] += (double)w[n][o * dim + d] * input[d * t + i];
                }
            return y;
        }
        double[] input = [.. x.Select(value => (double)value)], q = Project(input, 0), k = Project(input, 1), v = Project(input, 2), context = new double[dim * t];
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < t; i++)
            {
                double Key(int d, int j) => k[(h * headDim + d) * t + j] + (Math.Abs(j - i) <= window ? relK[(j - i + window) * headDim + d] : 0);
                double Value(int d, int j) => v[(h * headDim + d) * t + j] + (Math.Abs(j - i) <= window ? relV[(j - i + window) * headDim + d] : 0);
                double[] weights = [.. Enumerable.Range(0, t).Select(j => Math.Exp(Enumerable.Range(0, headDim).Sum(d => q[(h * headDim + d) * t + i] * Key(d, j)) / Math.Sqrt(headDim)))];
                double sum = weights.Sum();
                for (int d = 0; d < headDim; d++)
                    for (int j = 0; j < t; j++) context[(h * headDim + d) * t + i] += weights[j] / sum * Value(d, j);
            }
        double[] expected = Project(context, 3);

        float[] actual = VitsAttentionKernels.RelPositionSelfAttention(x, t, dim, heads, window, w[0], b[0], w[1], b[1], w[2], b[2], w[3], b[3], relK, relV);

        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-4);
    }
}
