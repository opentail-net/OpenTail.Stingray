using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public class GroupedConv1dTests
{
    [Theory]
    [InlineData(1, 8, 2, 5)] // shorter than the kernel
    [InlineData(48, 32, 4, 31)] // one block
    [InlineData(131, 32, 2, 7)] // several, the last one short
    public void MatchesTheSumsWrittenOut(int t, int channels, int groups, int kernel)
    {
        var random = new Random(3);
        float[] Some(int n) => [.. Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        int width = channels / groups;
        float[] x = Some(t * channels), weight = Some(channels * width * kernel), bias = Some(channels);

        using var conv = new GroupedConv1d(weight, bias, groups, kernel);
        var y = conv.Forward(x, t);

        for (int time = 0; time < t; time++)
            for (int o = 0; o < channels; o++)
            {
                double sum = bias[o];
                for (int c = 0; c < width; c++)
                    for (int k = 0; k < kernel; k++)
                        if (time - kernel / 2 + k is var at && at >= 0 && at < t) sum += (double)weight[(o * width + c) * kernel + k] * x[at * channels + o / width * width + c];
                Assert.Equal(sum, y[time * channels + o], 1e-4);
            }
    }

    [Fact]
    public void RefusesWeightsOfAnotherShape() => Assert.Throws<ArgumentException>(() => new GroupedConv1d(new float[10], new float[8], groups: 2, kernel: 5));
}
