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

    /// <summary>Asking for the last rows only leaves work out of the last block, and must not change them.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Run_FromALaterRow_GivesTheSameRows(bool causal)
    {
        const int D = BarkArchitecture.Hidden, Rows = 40, From = 29;
        var rng = new Random(4);
        float[] Values(int n, float size) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() - 0.5) * size; return v; }
        DenseMatrix Matrix(int outDim, int inDim) => DenseMatrix.Create(Values(outDim * inDim, 0.1f), outDim, inDim, DensePrecision.Float32);
        BarkBlock Block() => new()
        {
            Norm1 = Values(D, 2), Norm1Bias = Values(D, 1), Norm2 = Values(D, 2), Norm2Bias = Values(D, 1),
            AttProj = Matrix(3 * D, D), OutProj = Matrix(D, D), MlpIn = Matrix(BarkArchitecture.MlpHidden, D), MlpOut = Matrix(D, BarkArchitecture.MlpHidden),
        };
        BarkBlock[] blocks = [Block(), Block()];
        float[] x = Values(Rows * D, 2);
        HeadKvCache[]? Cache() => causal ? [NewCache(), NewCache()] : null;

        float[] all = BarkBlocks.Run(blocks, [.. x], Rows, 0, Cache());
        float[] last = BarkBlocks.Run(blocks, [.. x], Rows, From, Cache());

        for (int i = 0; i < (Rows - From) * D; i++) Assert.Equal(all[From * D + i], last[i], tolerance: 1e-4f);
    }

    private static HeadKvCache NewCache() => new(BarkArchitecture.Heads, BarkArchitecture.HeadDim);
}
