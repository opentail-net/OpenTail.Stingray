using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>Bark's layers and sampling without a checkpoint.</summary>
public sealed class BarkFastTests
{
    /// <summary>The draw must be the one that sorting all the candidates gives, for the same random numbers.</summary>
    [Theory]
    [InlineData(50)]
    [InlineData(0)]
    public void SampleFrom_DrawsAsAFullSortWould(int topK)
    {
        const float Temperature = 0.7f;
        var rng = new Random(3);
        for (int round = 0; round < 200; round++)
        {
            float[] logits = [.. Enumerable.Range(0, 2000).Select(_ => (float)(rng.NextDouble() * 12))];
            int[] order = topK == 0 ? [.. Enumerable.Range(0, logits.Length)] : [.. Enumerable.Range(0, logits.Length).OrderByDescending(i => logits[i]).Take(topK)];
            double max = order.Max(i => logits[i] / Temperature);
            double[] weights = [.. order.Select(i => Math.Exp(logits[i] / Temperature - max))];
            double at = new Random(round).NextDouble() * weights.Sum(), sum = 0;
            int expected = order[^1];
            for (int i = 0; i < order.Length; i++)
                if (at < (sum += weights[i])) { expected = order[i]; break; }

            Assert.Equal(expected, BarkPipeline.SampleFrom(logits, Temperature, topK, new Random(round)));
        }
    }
}
