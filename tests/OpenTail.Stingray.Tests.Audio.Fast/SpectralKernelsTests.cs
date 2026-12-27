using OpenTail.Stingray.Audio.Primitives;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The inverse transforms against their definitions, computed term by term in double precision.</summary>
public sealed class SpectralKernelsTests
{
    private static float[] Noise(int count, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
    }

    /// <summary>4, 64 and 1024 take the halving way, 6 and 400 the table.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(6)]
    [InlineData(64)]
    [InlineData(400)]
    [InlineData(1280)] // Vocos for EnCodec's codes
    [InlineData(1024)]
    public void InverseRealFft_IsTheDefinition(int n)
    {
        int bins = n / 2 + 1;
        float[] real = Noise(bins, 1), imag = Noise(bins, 2), ours = new float[n];
        SpectralKernels.InverseRealFft(real, imag, ours);
        for (int t = 0; t < n; t++)
        {
            double sum = real[0] + (t % 2 == 0 ? 1 : -1) * real[n / 2];
            for (int k = 1; k < n / 2; k++)
            {
                double angle = 2 * Math.PI * ((long)k * t % n) / n;
                sum += 2 * (real[k] * Math.Cos(angle) - imag[k] * Math.Sin(angle));
            }
            Assert.Equal(sum / n, ours[t], 1e-5);
        }
    }

    /// <summary>A sound taken apart in overlapping columns comes back whole, and what no column reaches is silent. 70 columns are more than are done together.</summary>
    [Theory]
    [InlineData(64, 16, 70)]
    [InlineData(20, 5, 9)]
    public void InverseStft_GivesTheSoundBack(int nFft, int hop, int columns)
    {
        int bins = nFft / 2 + 1, all = (columns - 1) * hop + nFft, skip = nFft / 2;
        float[] sound = Noise(all, 3), window = SpectralKernels.CreateHannWindow(nFft), real = new float[columns * bins], imag = new float[columns * bins];
        for (int c = 0; c < columns; c++)
            for (int k = 0; k < bins; k++)
            {
                double re = 0, im = 0;
                for (int n = 0; n < nFft; n++)
                {
                    double angle = 2 * Math.PI * (k * n % nFft) / nFft, value = sound[c * hop + n] * window[n];
                    (re, im) = (re + value * Math.Cos(angle), im - value * Math.Sin(angle));
                }
                (real[c * bins + k], imag[c * bins + k]) = ((float)re, (float)im);
            }

        var back = new float[all - skip + 10];
        SpectralKernels.InverseStft(real, imag, columns, nFft, hop, skip, back);
        for (int i = 0; i < all - skip - hop; i++) Assert.Equal(sound[skip + i], back[i], 1e-3f);
        Assert.All(back[^10..], value => Assert.Equal(0f, value));
    }
}
