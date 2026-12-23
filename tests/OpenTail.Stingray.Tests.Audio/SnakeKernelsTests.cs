using OpenTail.Stingray.Cpu;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio;

public class SnakeKernelsTests
{
    /// <summary>Against double precision, over small and large angles, with a length that leaves a tail.</summary>
    [Theory]
    [InlineData(1f, 0.5f)]
    [InlineData(20f, 7.3f)]
    [InlineData(500f, 2f)]
    public void Run_MatchesTheFormula(float range, float alpha)
    {
        var random = new Random(5);
        float scale = 1f / alpha;
        var x = new float[1003];
        for (int i = 0; i < x.Length; i++) x[i] = ((float)random.NextDouble() * 2f - 1f) * range;
        var y = new float[x.Length];
        SnakeKernels.Run(x, y, alpha, scale);
        for (int i = 0; i < x.Length; i++)
        {
            double sin = Math.Sin((double)(x[i] * alpha));
            Assert.Equal(x[i] + sin * sin * scale, y[i], 1e-6 * Math.Max(1.0, Math.Abs(x[i])));
        }
    }

    [Fact]
    public void InPlace_PerValue_AndPerChannel_GiveTheSameBits()
    {
        const int channels = 3, t = 37;
        var x = Enumerable.Range(0, channels * t).Select(i => MathF.Cos(i) * 4f).ToArray();
        float[] alpha = [0.7f, 0f, -2.5f];
        var expected = new float[x.Length];
        SnakeKernels.Channels(x, expected, alpha, channels, t);
        Assert.Equal(x.AsSpan(t, t).ToArray(), expected.AsSpan(t, t).ToArray()); // alpha 0 adds nothing

        var inPlace = (float[])x.Clone();
        SnakeKernels.Channels(inPlace, inPlace, alpha, channels, t);
        Assert.Equal(expected, inPlace);

        var perValue = new float[t];
        SnakeKernels.Run(x.AsSpan(0, t), perValue, Enumerable.Repeat(0.7f, t).ToArray(), Enumerable.Repeat(1f / 0.7f, t).ToArray());
        Assert.Equal(expected.AsSpan(0, t).ToArray(), perValue);
    }
}
