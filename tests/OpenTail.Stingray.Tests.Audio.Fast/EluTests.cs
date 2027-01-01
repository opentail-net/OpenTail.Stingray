using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public class EluTests
{
    /// <summary>Every length, with and without a rest after the last whole vector, and one long enough to be shared out between threads.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(8)]
    [InlineData(21)]
    [InlineData((1 << 15) + 5)]
    public void EluInPlace_IsTheFunctionWrittenOut(int length)
    {
        var random = new Random(4);
        float[] x = [.. Enumerable.Range(0, length).Select(_ => (float)(random.NextDouble() * 24 - 12))];
        float[] shared = [.. x], alone = [.. x];
        DenseKernels.EluInPlace(shared);
        DenseKernels.EluInPlace(alone.AsSpan());

        for (int i = 0; i < length; i++) Assert.Equal(x[i] > 0 ? x[i] : Math.Exp(x[i]) - 1, alone[i], 2e-7);
        for (int i = 0; i < length; i++) Assert.Equal(alone[i], shared[i], 2e-7);
    }

    [Fact]
    public void EluInPlace_KeepsZeroAndTheLimits()
    {
        float[] x = [0f, -0f, float.PositiveInfinity, float.NegativeInfinity, float.NaN, -100f, 1e-30f, 3f, 0f, float.NegativeInfinity];
        DenseKernels.EluInPlace(x);
        Assert.Equal([0f, 0f, float.PositiveInfinity, -1f, float.NaN, -1f, 1e-30f, 3f, 0f, -1f], x);
    }
}
