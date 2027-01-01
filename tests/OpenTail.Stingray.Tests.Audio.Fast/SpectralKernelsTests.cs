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

    /// <summary>The sizes of the listeners' front ends, small ones, and two with other factors (14 and 9), which take the table.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(6)]
    [InlineData(9)]
    [InlineData(14)]
    [InlineData(30)]
    [InlineData(400)]
    [InlineData(512)]
    [InlineData(1024)]
    [InlineData(1920)]
    public void ComputePowerSpectrum_IsTheDefinition(int n)
    {
        float[] samples = Noise(n, 7), ours = new float[n / 2 + 1];
        SpectralKernels.ComputePowerSpectrum(samples, ours);
        for (int k = 0; k < ours.Length; k++)
        {
            double re = 0, im = 0;
            for (int t = 0; t < n; t++)
            {
                var (sin, cos) = Math.SinCos(2 * Math.PI * ((long)k * t % n) / n);
                (re, im) = (re + samples[t] * cos, im + samples[t] * sin);
            }
            Assert.Equal(re * re + im * im, ours[k], n * 1e-5); // a frequency's power is n / 3 on average
        }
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

    /// <summary>A sound taken apart in overlapping columns comes back whole, and what no column reaches is silent. 64 takes the halving way, the others the product of matrices.
    /// 70 and 520 columns are more than are done together.</summary>
    [Theory]
    [InlineData(64, 16, 70)]
    [InlineData(20, 5, 9)]
    [InlineData(12, 4, 520)]
    [InlineData(736, 184, 5)] // ZONOS3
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

    /// <summary>The product of matrices is at least as close to the exact sum (in double precision) as the plain sum in floats is. 1280 is Bark's size, 1920 NeuTTS's.</summary>
    [Theory]
    [InlineData(1280)]
    [InlineData(1920)]
    public void InverseStft_AsAProduct_IsNoFurtherFromTheExactSum(int nFft)
    {
        int bins = nFft / 2 + 1;
        float[] real = Noise(bins, 5), imag = Noise(bins, 6), window = SpectralKernels.CreateHannWindow(nFft), plain = new float[nFft], product = new float[nFft];
        for (int k = 0; k < bins; k++) (real[k], imag[k]) = (real[k] / (1 + k), imag[k] / (1 + k)); // as in speech, the low frequencies are the loud ones
        (imag[0], imag[^1]) = (0, 0);
        SpectralKernels.InverseRealFft(real, imag, plain);
        SpectralKernels.InverseStft(real, imag, columns: 1, nFft, hop: nFft / 4, skip: 0, product);
        double plainError = 0, productError = 0;
        for (int t = nFft / 8; t < nFft - nFft / 8; t++) // where the window is well away from 0
        {
            double exact = real[0] + (t % 2 == 0 ? real[^1] : -real[^1]);
            for (int k = 1; k < bins - 1; k++)
            {
                double angle = 2 * Math.PI * ((long)k * t % nFft) / nFft;
                exact += 2 * (real[k] * Math.Cos(angle) - imag[k] * Math.Sin(angle));
            }
            exact /= nFft;
            plainError += Math.Pow(plain[t] - exact, 2);
            productError += Math.Pow((double)product[t] * window[t] - exact, 2); // a lone column comes out divided by its window
        }
        TestContext.Current.TestOutputHelper?.WriteLine($"{nFft}: plain sum {Math.Sqrt(plainError):E2}, product {Math.Sqrt(productError):E2}");
        Assert.True(productError <= 1.1 * plainError, $"product {productError:E2}, plain sum {plainError:E2}");
    }

    /// <summary>Each value is the sum over a band of the frame's power (or its root), with silence beyond both ends; rows past the frames asked for stay as they were.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LogMel_IsTheSumOverEachBand(bool root)
    {
        const int size = 16, hop = 5, bins = size / 2 + 1, bands = 3, frames = 4;
        float[] pcm = Noise(22, 3), window = SpectralKernels.InTheMiddle(SpectralKernels.CreateSymmetricHannWindow(10), size), mel = [.. Enumerable.Repeat(7f, (frames + 1) * bands)];
        var bank = new float[bands * bins]; // the last band has no weights at all
        (bank[2], bank[3], bank[bins], bank[bins + 8]) = (0.5f, 1f, 2f, 3f);
        SpectralKernels.LogMel(pcm, mel, frames, window, bank, hop, 0.97f, root);
        for (int t = 0; t < frames; t++)
        {
            var frame = new float[size];
            for (int i = 0; i < size; i++)
                if (t * hop + i - size / 2 is var at && at >= 0 && at < pcm.Length) frame[i] = window[i] * (pcm[at] - (at > 0 ? 0.97f * pcm[at - 1] : 0));
            var power = new float[bins];
            SpectralKernels.ComputePowerSpectrum(frame, power);
            if (root) for (int k = 0; k < bins; k++) power[k] = MathF.Sqrt(power[k]);
            for (int m = 0; m < bands; m++)
            {
                float energy = 0;
                for (int k = 0; k < bins; k++) energy += power[k] * bank[m * bins + k];
                Assert.Equal(MathF.Log(energy + 1f / (1 << 24)), mel[t * bands + m], 1e-5f);
            }
        }
        Assert.All(mel[(frames * bands)..], value => Assert.Equal(7f, value));
    }

    [Fact]
    public void InTheMiddle_PutsZerosOnBothSides() => Assert.Equal([0, 0, 1, 2, 3, 0, 0, 0], SpectralKernels.InTheMiddle([1, 2, 3], 8));
}
