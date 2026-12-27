using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The decoder's layer norms and layout changes, held to the plain loops they replaced, bit for bit.</summary>
public sealed class CfmUNetKernelsTests
{
    [Theory]
    [InlineData(256, 100)] // three stretches of frames and a part of one
    [InlineData(320, 32)]
    [InlineData(7, 5)]
    [InlineData(3, 1)]
    public void Layer_norms_and_sums_match_the_plain_loops(int channels, int frames)
    {
        var random = new Random(7);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 6 - 2)];
        float[] x = Values(channels * frames), weight = Values(channels), bias = Values(channels), rows = Values(channels * frames);

        float[] normed = new float[x.Length], turned = new float[x.Length], sum = new float[x.Length];
        for (int t = 0; t < frames; t++)
        {
            double mean = 0, variance = 0;
            for (int c = 0; c < channels; c++) mean += x[c * frames + t];
            mean /= channels;
            for (int c = 0; c < channels; c++) { double d = x[c * frames + t] - mean; variance += d * d; }
            variance /= channels;
            float scale = (float)(1.0 / Math.Sqrt(variance + 1e-5f));
            for (int c = 0; c < channels; c++)
            {
                turned[t * channels + c] = normed[c * frames + t] = (float)((x[c * frames + t] - mean) * scale) * weight[c] + bias[c];
                sum[c * frames + t] = x[c * frames + t] + rows[t * channels + c];
            }
        }

        var actual = new float[x.Length];
        CfmUNetKernels.LayerNormChannelFirst(x, actual, channels, frames, weight, bias);
        Assert.Equal(normed, actual);
        CfmUNetKernels.LayerNormChannelFirstToRowMajor(x, actual, channels, frames, weight, bias);
        Assert.Equal(turned, actual);
        CfmUNetKernels.AddRowMajor(x, rows, actual, channels, frames);
        Assert.Equal(sum, actual);
        CfmUNetKernels.LayerNormChannelFirst(x, x, channels, frames, weight, bias);
        Assert.Equal(normed, x);
    }
}
