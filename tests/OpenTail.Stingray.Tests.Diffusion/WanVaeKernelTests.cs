using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The two hand-written parts of the Wan, Qwen-Image and Krea-2 picture decoder, against their formulas written out plainly.</summary>
public class WanVaeKernelTests
{
    private static float[] Values(int count, int seed)
    {
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = random.NextSingle() * 4f - 2f;
        return values;
    }

    [Theory]
    [InlineData(8, 1)]
    [InlineData(24, 35)]
    [InlineData(48, 130)]
    public void Attention_over_positions_matches_the_formula(int channels, int positions)
    {
        var qkv = Values(3 * channels * positions, 11);
        var actual = WanVaeDecoder3D.AttendPositions(qkv, channels, positions);

        Assert.Equal(channels * positions, actual.Length);
        for (int to = 0; to < positions; to++)
        {
            var weights = new double[positions];
            for (int from = 0; from < positions; from++)
            {
                double dot = 0;
                for (int c = 0; c < channels; c++) dot += (double)qkv[c * positions + to] * qkv[(channels + c) * positions + from];
                weights[from] = Math.Exp(dot / Math.Sqrt(channels));
            }
            double sum = weights.Sum();
            for (int c = 0; c < channels; c++)
            {
                double expected = 0;
                for (int from = 0; from < positions; from++) expected += weights[from] / sum * qkv[(2 * channels + c) * positions + from];
                Assert.Equal(expected, actual[c * positions + to], 1e-4);
            }
        }
    }

    // 70 x 60 positions are more than one block of 4096, with a shorter last one.
    [Theory]
    [InlineData(1, 3, 5)]
    [InlineData(2, 70, 60)]
    public void Channel_norm_matches_the_formula(int frames, int height, int width)
    {
        const int Channels = 6;
        int positions = height * width;
        var x = Values(Channels * frames * positions, 5);
        var gamma = Values(Channels, 6);
        var actual = WanVaeDecoder3D.ChannelRmsNorm(x, gamma, Channels, frames, height, width, 1e-12f);

        for (int t = 0; t < frames; t++)
            for (int s = 0; s < positions; s++)
            {
                double squares = 0;
                for (int c = 0; c < Channels; c++) squares += Math.Pow(x[(c * frames + t) * positions + s], 2);
                double rms = Math.Sqrt(squares / Channels + 1e-12);
                for (int c = 0; c < Channels; c++)
                {
                    int at = (c * frames + t) * positions + s;
                    Assert.Equal(x[at] / rms * gamma[c], actual[at], 1e-4);
                }
            }
    }
}
