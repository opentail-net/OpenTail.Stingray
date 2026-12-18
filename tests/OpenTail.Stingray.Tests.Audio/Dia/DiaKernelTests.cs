using OpenTail.Stingray.Audio.Primitives;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// The batched mat-vec that the Dia decoder uses for its two-row (guided) steps, checked against a plain dot product at the
/// shapes Dia uses. Weight layout is row-major [outDim, inDim], as in PyTorch.
/// </summary>
public sealed class DiaKernelTests
{
    private static float[] Naive(float[] x, float[] w, int rows, int inDim, int outDim)
    {
        var y = new float[rows * outDim];
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outDim; o++)
            {
                double acc = 0;
                for (int i = 0; i < inDim; i++)
                    acc += (double)w[o * inDim + i] * x[r * inDim + i];
                y[r * outDim + o] = (float)acc;
            }
        return y;
    }

    [Theory]
    [InlineData(2, 2048, 2048)]
    [InlineData(2, 2048, 512)]
    [InlineData(2, 2048, 9252)]
    [InlineData(2, 8192, 2048)]
    [InlineData(2, 1024, 2048)]
    [InlineData(5, 1024, 4096)]
    public void LinearBatchedNoBias_MatchesNaiveDotProduct(int rows, int inDim, int outDim)
    {
        var rng = new Random(7);
        float[] w = new float[outDim * inDim];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        float[] x = new float[rows * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        float[] expected = Naive(x, w, rows, inDim, outDim);
        float[] actual = new float[rows * outDim];
        DenseKernels.LinearBatchedNoBias(x, w, actual, rows, inDim, outDim);

        float maxErr = 0f;
        for (int i = 0; i < expected.Length; i++)
            maxErr = MathF.Max(maxErr, MathF.Abs(expected[i] - actual[i]));
        Assert.True(maxErr < 1e-3f, $"max abs error {maxErr} at shape {rows}x{inDim}->{outDim}");
    }

    [Fact]
    public void LinearBatchedNoBias_RowsMatchSingleRowCalls()
    {
        // Batching must not change a row: row 1 of a two-row call equals a one-row call on that input.
        int inDim = 2048, outDim = 9252;
        var rng = new Random(11);
        float[] w = new float[outDim * inDim];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        float[] x = new float[2 * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        float[] both = new float[2 * outDim];
        DenseKernels.LinearBatchedNoBias(x, w, both, 2, inDim, outDim);
        float[] second = new float[outDim];
        DenseKernels.LinearBatchedNoBias(x.AsSpan(inDim, inDim), w, second, 1, inDim, outDim);

        float maxErr = 0f;
        for (int o = 0; o < outDim; o++)
            maxErr = MathF.Max(maxErr, MathF.Abs(both[outDim + o] - second[o]));
        Assert.True(maxErr < 1e-3f, $"row 1 differs from single-row call by {maxErr}");
    }
}
