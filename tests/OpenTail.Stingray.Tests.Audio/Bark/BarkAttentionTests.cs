using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Bark;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark's shared block attention (causal for the prompt prefill, non-causal for the fine model) against a naive per-position
/// reference on random data. No checkpoint is needed.
/// </summary>
public sealed class BarkAttentionTests
{
    private static float[] Naive(float[] qkv, int len, bool causal)
    {
        const int D = BarkArchitecture.Hidden;
        const int H = BarkArchitecture.HeadDim;
        const int Stride = 3 * D;
        var merged = new float[len * D];
        float scale = 1f / MathF.Sqrt(H);
        for (int head = 0; head < BarkArchitecture.Heads; head++)
        {
            int ho = head * H;
            for (int i = 0; i < len; i++)
            {
                int last = causal ? i : len - 1;
                var s = new double[last + 1];
                double max = double.NegativeInfinity;
                for (int j = 0; j <= last; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < H; d++) dot += (double)qkv[i * Stride + ho + d] * qkv[j * Stride + D + ho + d];
                    s[j] = dot * scale;
                    max = Math.Max(max, s[j]);
                }
                double sum = 0;
                for (int j = 0; j <= last; j++) { s[j] = Math.Exp(s[j] - max); sum += s[j]; }
                for (int d = 0; d < H; d++)
                {
                    double acc = 0;
                    for (int j = 0; j <= last; j++) acc += s[j] / sum * qkv[j * Stride + 2 * D + ho + d];
                    merged[i * D + ho + d] = (float)acc;
                }
            }
        }
        return merged;
    }

    [Theory]
    [InlineData(37, true)]
    [InlineData(37, false)]
    [InlineData(257, true)]
    [InlineData(1, true)]
    public void Multihead_MatchesTheNaiveReference(int len, bool causal)
    {
        const int D = BarkArchitecture.Hidden;
        var rng = new Random(len * 2 + (causal ? 1 : 0));
        var qkv = new float[len * 3 * D];
        for (int i = 0; i < qkv.Length; i++) qkv[i] = (float)(rng.NextDouble() * 2 - 1);

        var actual = new float[len * D];
        Gpt2Network.Attend(qkv, len, first: 0, actual, D, BarkArchitecture.Heads, causal);
        float[] expected = Naive(qkv, len, causal);

        float maxDiff = 0;
        for (int i = 0; i < actual.Length; i++) maxDiff = MathF.Max(maxDiff, MathF.Abs(actual[i] - expected[i]));
        Assert.True(maxDiff < 1e-4f, $"len {len}, causal {causal}: max abs diff {maxDiff}");
    }
}
