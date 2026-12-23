using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class PackedAttentionTests
{
    [Theory]
    [InlineData(5, 7, 2, 24, 2, 0)]      // fewer tokens than a panel, a head that does not fill one
    [InlineData(130, 130, 4, 64, 4, 0)]  // more queries than a block
    [InlineData(40, 33, 8, 128, 2, 0)]   // four heads to one key-value head
    [InlineData(330, 330, 2, 24, 1, 20)] // each query sees the 20 keys on either side of it
    [InlineData(20, 20, 2, 32, 2, 3)]
    public void Matches_the_definition(int qSeq, int kvSeq, int heads, int headDim, int kvHeads, int window)
    {
        var random = new Random(5);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        float[] q = Values(qSeq * heads * headDim), k = Values(kvSeq * kvHeads * headDim), v = Values(kvSeq * kvHeads * headDim);
        var actual = new float[q.Length];
        (int From, int To) Range(int i) => window == 0 ? (0, kvSeq) : (Math.Max(0, i - window), Math.Min(kvSeq, i + window + 1));
        PackedAttention.Run(q, k, v, actual, qSeq, kvSeq, heads, headDim, kvHeads, range: window == 0 ? null : Range);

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
                    weights[j] = Math.Exp(dot / Math.Sqrt(headDim));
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
}
