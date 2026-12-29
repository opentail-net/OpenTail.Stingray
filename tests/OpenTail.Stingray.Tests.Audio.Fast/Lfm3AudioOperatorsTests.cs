using OpenTail.Stingray.Audio.Lfm3;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3AudioOperatorsTests
{
    [Fact]
    public void ShortConv_IsCausalAndGated()
    {
        float[] result = Lfm3AudioOperators.ShortConv([1, 2, 1, 1, 2, 2, 1, 2, 3], [1, 10, 100], 1);
        Assert.Equal(new float[] { 200, 420, 642 }, result);
    }

    [Fact]
    public void Attention_UsesGroupedKeysAndCausalWindow()
    {
        float[] result = Lfm3AudioOperators.Attention(new float[12], new float[6],
            [1, 10, 3, 30, 5, 50], 3, 4, 2, 1, 2);
        Assert.Equal(new float[] { 1, 1, 10, 10, 2, 2, 20, 20, 4, 4, 40, 40 }, result);
    }

    [Fact]
    public void Rope_RotatesNeoXHalvesWithoutChangingFirstPosition()
    {
        float[] values = [1, 0, 0, 0, 1, 0, 0, 0];
        Lfm3AudioOperators.ApplyRope(values, 2, 1, 4, 1);
        Assert.Equal(1, values[0]);
        Assert.InRange(Math.Abs(values[4] - MathF.Cos(1)), 0, 0.00001f);
        Assert.InRange(Math.Abs(values[6] - MathF.Sin(1)), 0, 0.00001f);
    }
}
