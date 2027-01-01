using System.Collections.Concurrent;
using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio;

/// <summary>How many crossings of the sinc the filter takes in on each side: more make its edge steeper.</summary>
public enum ResampleQuality
{
    /// <summary>torchaudio's default, for networks that were trained on sound resampled by it and hear the difference (CAM++).</summary>
    Torchaudio = 6,
    SuperFast = 8,
    Fast = 16,
    Balanced = 32,
    HighQuality = 64,
    BestQuality = 128
}

/// <summary>
/// Windowed-sinc resampling between any two rates. Sound that no longer fits under half the new rate is filtered out. Each of the few
/// positions an output sample can have between two input samples has its own filter, made once.
/// </summary>
public static class AudioResampler
{
    /// <summary>Where the filter cuts, as a share of half the lower rate: torchaudio's <c>rolloff</c>, and the middle of the edge of soxr's HQ filter (librosa's default), which ends at half the lower rate.</summary>
    private const double TorchaudioCut = 0.99, Cut = 0.9565;

    private static readonly ConcurrentDictionary<KernelKey, double[][]> s_kernelPhaseBanks = new();

    private readonly record struct KernelKey(ResampleQuality Quality, int Numerator, int Denominator);

    /// <summary>
    /// Resamples interleaved floating-point audio from <paramref name="inRate"/> to <paramref name="outRate"/>.
    /// </summary>
    public static float[] Resample(
        ReadOnlySpan<float> inputData,
        int inRate,
        int outRate,
        int channels = 1,
        ResampleQuality quality = ResampleQuality.Balanced)
    {
        if (inRate <= 0 || outRate <= 0)
            throw new ArgumentException("Sample rates must be positive.");
        if (channels <= 0)
            throw new ArgumentException("Channel count must be positive.", nameof(channels));
        if (inputData.Length == 0)
            return [];
        if (inputData.Length % channels != 0)
            throw new ArgumentException("Input data length must be divisible by the number of channels.", nameof(inputData));

        if (inRate == outRate)
            return inputData.ToArray();

        double ratio = (double)outRate / inRate;
        int rateGcd = Gcd(inRate, outRate);
        int p = inRate / rateGcd;
        int q = outRate / rateGcd;
        double[][] phaseBank = s_kernelPhaseBanks.GetOrAdd(new KernelKey(quality, p, q), static k => MakeFilters(k));

        if (channels == 1) return ResampleSingleChannel(inputData, ratio, p, q, phaseBank);

        // Multi-channel: split -> resample each -> interleave
        int frames = inputData.Length / channels;
        float[][] channelData = new float[channels][];
        for (int c = 0; c < channels; c++)
        {
            channelData[c] = new float[frames];
            for (int i = 0; i < frames; i++)
                channelData[c][i] = inputData[i * channels + c];
        }

        float[][] resampledChannels = new float[channels][];
        Parallel.For(0, channels, c =>
        {
            resampledChannels[c] = ResampleSingleChannel(channelData[c], ratio, p, q, phaseBank);
        });

        int outFrames = resampledChannels[0].Length;
        float[] output = new float[outFrames * channels];
        for (int i = 0; i < outFrames; i++)
        {
            for (int c = 0; c < channels; c++)
                output[i * channels + c] = resampledChannels[c][i];
        }

        return output;
    }

    private static float[] ResampleSingleChannel(ReadOnlySpan<float> channel, double ratio, int p, int q, double[][] phaseBank)
    {
        int outputLength = (int)Math.Round(channel.Length * ratio), taps = phaseBank[0].Length, half = taps / 2;
        if (outputLength <= 0) return [];

        // The first and last sample go on beyond the ends, so that no output sample needs a check.
        int pad = half + 16;
        var padded = new double[channel.Length + 2 * pad];
        padded.AsSpan(0, pad).Fill(channel[0]);
        TensorPrimitives.ConvertChecked(channel, padded.AsSpan(pad, channel.Length));
        padded.AsSpan(pad + channel.Length).Fill(channel[^1]);

        var output = new float[outputLength];
        if (outputLength >= 4096) Parallel.For(0, outputLength, One);
        else for (int i = 0; i < outputLength; i++) One(i);
        return output;

        void One(int i)
        {
            (long center, long phase) = Math.DivRem((long)i * p, q);
            output[i] = (float)TensorPrimitives.Dot<double>(padded.AsSpan(pad + (int)center - half + 1, taps), phaseBank[phase]);
        }
    }

    /// <summary>One filter for each position between two input samples.</summary>
    private static double[][] MakeFilters(KernelKey key)
    {
        // Going down, the filter is stretched so that it cuts at the new, lower limit. Going up there is nothing to take out.
        int crossings = (int)key.Quality;
        double lower = Math.Min(1, (double)key.Denominator / key.Numerator), cut = key.Quality == ResampleQuality.Torchaudio ? TorchaudioCut * lower : lower < 1 ? Cut * lower : 1;
        int half = (int)Math.Ceiling(crossings / cut);
        var bank = new double[key.Denominator][];
        for (int phase = 0; phase < bank.Length; phase++)
        {
            double[] weights = bank[phase] = new double[2 * half];
            for (int i = 0; i < weights.Length; i++)
            {
                double x = cut * ((double)phase / key.Denominator - (i - half + 1));
                weights[i] = Sinc(x) * Hann(x, crossings);
            }
            TensorPrimitives.Divide(weights, TensorPrimitives.Sum<double>(weights), weights); // a steady level stays the same
        }
        return bank;
    }

    private static double Sinc(double x)
    {
        if (Math.Abs(x) < 1e-9) return 1.0;
        double px = Math.PI * x;
        return Math.Sin(px) / px;
    }

    private static double Hann(double x, int L)
    {
        if (Math.Abs(x) > L) return 0.0;
        return 0.5 * (1.0 + Math.Cos(Math.PI * x / L));
    }

    private static int Gcd(int a, int b)
    {
        a = Math.Abs(a);
        b = Math.Abs(b);
        while (b != 0)
        {
            (a, b) = (b, a % b);
        }
        return a == 0 ? 1 : a;
    }
}
