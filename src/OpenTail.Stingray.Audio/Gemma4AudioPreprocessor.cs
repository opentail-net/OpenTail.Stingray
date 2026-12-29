// Copyright (c) Zhongkai Fu. All rights reserved.
// Adapted from TensorSharp Gemma4AudioPreprocessor under BSD-3-Clause.
// See third_party/licenses/TensorSharp-BSD-3-Clause.txt.
using System.Numerics;

namespace OpenTail.Stingray.Audio;

internal enum Gemma4AudioLogPolicy { HuggingFaceAddFloor, LlamaClampFloor }

/// <summary>Gemma 4 audio frontend. Input is mono PCM at 16 kHz, output is frame-major log-mel.</summary>
internal static class Gemma4AudioPreprocessor
{
    private const int SampleRate = 16000;
    private const int MelBins = 128;
    private const double FrameLengthMs = 20.0;
    private const double HopLengthMs = 10.0;
    private const double MinFrequency = 0.0;
    private const double MaxFrequency = 8000.0;
    private const double MelFloor = 1e-3;

    private static readonly int FrameLength = (int)Math.Round(SampleRate * FrameLengthMs / 1000.0); // 320
    private static readonly int HopLength = (int)Math.Round(SampleRate * HopLengthMs / 1000.0); // 160
    private static readonly int FftLength = ComputeFftLength();
    private static readonly int NumFreqBins = FftLength / 2 + 1;
    private static readonly Complex[][] FftTwiddles = BuildFftTwiddles();
    private static readonly double[] HannWindow = BuildWindow();
    private static readonly MelFilter[] MelFilters = BuildMelFilterBank(NumFreqBins, MelBins, MinFrequency, MaxFrequency, SampleRate);

    // Each triangular mel filter has only a few nonzero FFT bins. Store its
    // contiguous support in ascending-bin order rather than rereading a
    // mostly zero, strided 257-by-128 matrix for every analysis frame.
    private readonly record struct MelFilter(int FirstBin, double[] Weights);

    internal readonly record struct Features(float[] Mel, int Frames, int ValidTokens);

    /// <summary>Resample and pad to the frontend's 128-sample multiple, retaining the valid token count.</summary>
    internal static Features Prepare(float[] mono, int sampleRate, Gemma4AudioLogPolicy policy = Gemma4AudioLogPolicy.HuggingFaceAddFloor)
    {
        ArgumentNullException.ThrowIfNull(mono);
        if (sampleRate <= 0 || sampleRate > 384000) throw new ArgumentOutOfRangeException(nameof(sampleRate));
        ValidateSamples(mono);
        float[] samples = Gemma4AudioResampler.Resample(mono, sampleRate, SampleRate);
        int validTokens = ComputeAudioTokenCount(samples, padToMultiple: false);
        if (validTokens == 0) throw new InvalidDataException("Audio is too short to produce a valid audio token.");
        int padded = checked((samples.Length + 127) / 128 * 128);
        if (samples.Length != padded) Array.Resize(ref samples, padded);
        var (mel, frames) = ComputeMelSpectrogram(samples, policy);
        return new(mel, frames, validTokens);
    }

    public static (float[] melData, int numFrames) ComputeMelSpectrogram(float[] samples)
        => ComputeMelSpectrogram(samples, Gemma4AudioLogPolicy.HuggingFaceAddFloor);

    public static (float[] melData, int numFrames) ComputeMelSpectrogram(float[] samples, Gemma4AudioLogPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(samples);
        if (!Enum.IsDefined(policy)) throw new ArgumentOutOfRangeException(nameof(policy));
        ValidateSamples(samples);
        int numFrames = ComputeMelFrameCount(samples.Length);
        if (numFrames <= 0) return ([], 0);

        float[] result = new float[numFrames * MelBins];
        if (numFrames < 8)
        {
            var fftInput = new Complex[FftLength];
            for (int f = 0; f < numFrames; f++)
                ComputeMelFrame(samples, f, fftInput, result, policy);
        }
        else
        {
            Parallel.For(0, numFrames,
                () => new Complex[FftLength],
                (f, _, fftInput) =>
                {
                    ComputeMelFrame(samples, f, fftInput, result, policy);
                    return fftInput;
                },
                _ => { });
        }

        return (result, numFrames);
    }

    private static void ValidateSamples(float[] samples)
    {
        foreach (float sample in samples)
            if (!float.IsFinite(sample)) throw new InvalidDataException("Audio contains a non-finite sample.");
    }

    private static MelFilter[] BuildMelFilterBank(int numFreqBins, int numMels, double fMin, double fMax, int sr)
    {
        double HzToMel(double f) => 2595.0 * Math.Log10(1.0 + f / 700.0);
        double MelToHz(double m) => 700.0 * (Math.Pow(10.0, m / 2595.0) - 1.0);

        double melMin = HzToMel(fMin);
        double melMax = HzToMel(fMax);

        double[] melPts = new double[numMels + 2];
        for (int i = 0; i < melPts.Length; i++)
            melPts[i] = melMin + (double)i * (melMax - melMin) / (numMels + 1);
        double[] filterFreqs = new double[numMels + 2];
        for (int i = 0; i < melPts.Length; i++)
            filterFreqs[i] = MelToHz(melPts[i]);

        double[] fftFreqs = new double[numFreqBins];
        for (int i = 0; i < numFreqBins; i++)
            fftFreqs[i] = (double)i * sr / (2.0 * (numFreqBins - 1));

        var filters = new MelFilter[numMels];
        for (int m = 0; m < numMels; m++)
        {
            double fLeft = filterFreqs[m];
            double fCenter = filterFreqs[m + 1];
            double fRight = filterFreqs[m + 2];
            var weights = new double[numFreqBins];
            int first = numFreqBins, last = -1;
            for (int k = 0; k < numFreqBins; k++)
            {
                double f = fftFreqs[k];
                double v = 0;
                if (f >= fLeft && f <= fCenter && fCenter > fLeft)
                    v = (f - fLeft) / (fCenter - fLeft);
                else if (f > fCenter && f <= fRight && fRight > fCenter)
                    v = (fRight - f) / (fRight - fCenter);
                if (v > 0)
                {
                    weights[k] = v;
                    first = Math.Min(first, k);
                    last = k;
                }
            }
            filters[m] = last < 0 ? new MelFilter(0, Array.Empty<double>()) : new MelFilter(first, weights[first..(last + 1)]);
        }
        return filters;
    }

    private static void FFT(Complex[] x)
    {
        int n = x.Length;
        if (n <= 1) return;

        int j = 0;
        for (int i = 1; i < n; i++)
        {
            int bit = n >> 1;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) { var tmp = x[i]; x[i] = x[j]; x[j] = tmp; }
        }

        int stage = 0;
        for (int size = 2; size <= n; size <<= 1, ++stage)
        {
            int halfSize = size / 2;
            Complex[] twiddles = FftTwiddles[stage];
            for (int start = 0; start < n; start += size)
            {
                for (int k = 0; k < halfSize; k++)
                {
                    Complex t = twiddles[k] * x[start + k + halfSize];
                    x[start + k + halfSize] = x[start + k] - t;
                    x[start + k] = x[start + k] + t;
                }
            }
        }
    }

    private static Complex[][] BuildFftTwiddles()
    {
        var stages = new System.Collections.Generic.List<Complex[]>();
        for (int size = 2; size <= FftLength; size <<= 1)
        {
            var values = new Complex[size / 2];
            Complex step = new Complex(Math.Cos(2 * Math.PI / size), -Math.Sin(2 * Math.PI / size));
            Complex value = Complex.One;
            for (int k = 0; k < values.Length; ++k)
            {
                values[k] = value;
                value *= step;
            }
            stages.Add(values);
        }
        return stages.ToArray();
    }

    public static int ComputeAudioTokenCount(float[] samples, bool padToMultiple = true)
    {
        ArgumentNullException.ThrowIfNull(samples);
        int paddedLength = padToMultiple ? checked((samples.Length + 127) / 128 * 128) : samples.Length;
        int numFrames = ComputeMelFrameCount(paddedLength);
        if (numFrames <= 0) return 0;

        int tConv0 = (numFrames + 2 - 3) / 2 + 1;
        int tConv1 = (tConv0 + 2 - 3) / 2 + 1;
        return tConv1;
    }

    private static int ComputeMelFrameCount(int samples)
    {
        // HF unfolds frame_length+1 samples after prepending half a frame
        // of zeros, then drops the last sample before the FFT.
        int minimum = FrameLength + 1 - FrameLength / 2;
        return samples < minimum ? 0 : (samples - minimum) / HopLength + 1;
    }

    private static void ComputeMelFrame(float[] samples, int frameIndex, Complex[] fftInput, float[] result, Gemma4AudioLogPolicy policy)
    {
        int start = frameIndex * HopLength - FrameLength / 2;
        for (int i = 0; i < FrameLength; i++)
        {
            int sample = start + i;
            float value = sample < 0 || sample >= samples.Length ? 0 : samples[sample];
            fftInput[i] = new Complex(value * (float)HannWindow[i], 0);
        }
        for (int i = FrameLength; i < FftLength; i++)
            fftInput[i] = Complex.Zero;

        FFT(fftInput);

        // Every mel filter reads the same FFT magnitudes. Compute each
        // double-precision magnitude once without changing the filter
        // summation order or the HF logarithm policy.
        Span<double> magnitudes = stackalloc double[NumFreqBins];
        for (int k = 0; k < NumFreqBins; ++k) magnitudes[k] = fftInput[k].Magnitude;
        int dstOffset = frameIndex * MelBins;
        for (int m = 0; m < MelBins; m++)
        {
            double melVal = 0;
            var filter = MelFilters[m];
            for (int k = 0; k < filter.Weights.Length; k++)
                melVal += magnitudes[filter.FirstBin + k] * filter.Weights[k];
            result[dstOffset + m] = (float)Math.Log(policy == Gemma4AudioLogPolicy.LlamaClampFloor
                ? Math.Max(melVal, MelFloor) : melVal + MelFloor);
        }
    }

    private static int ComputeFftLength()
    {
        int fftLen = 1;
        while (fftLen < FrameLength) fftLen <<= 1;
        return fftLen;
    }

    private static double[] BuildWindow()
    {
        double[] window = new double[FrameLength];
        double arg = Math.PI * 2.0 / FrameLength;
        for (int i = 0; i < FrameLength; i++)
            window[i] = (float)(0.5 - 0.5 * Math.Cos(arg * i));
        return window;
    }
}
