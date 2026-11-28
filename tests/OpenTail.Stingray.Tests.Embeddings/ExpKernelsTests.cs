namespace OpenTail.Stingray.Tests.Embeddings;

/// <summary>
/// <see cref="ExpKernels.ExpInPlace"/> must agree with <see cref="MathF.Exp"/> on the range the attention softmax uses
/// (scores minus the row maximum, so x ≤ 0, down to where exp underflows) and on the tail after the 8-lane loop.
/// </summary>
public sealed class ExpKernelsTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(13)]
    [InlineData(453)]
    public void ExpInPlace_MatchesMathFExp(int length)
    {
        var x = Enumerable.Range(0, length).Select(i => -87f + 92f * i / length).ToArray();
        var expected = x.Select(MathF.Exp).ToArray();
        ExpKernels.ExpInPlace(x);
        for (int i = 0; i < x.Length; i++)
            Assert.True(MathF.Abs(x[i] - expected[i]) <= 1e-5f * expected[i] + 1e-30f, $"index {i}: {x[i]} vs {expected[i]}");
    }
}
