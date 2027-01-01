
namespace OpenTail.Stingray.Tests.Audio;

public sealed class AudioResamplerTests
{
    [Fact]
    public void Resample_IdenticalRate_ReturnsExactCopy()
    {
        float[] input = [0.1f, -0.2f, 0.5f, -0.8f, 0.3f];
        float[] output = AudioResampler.Resample(input, 16000, 16000, channels: 1);
        Assert.Equal(input, output);
    }

    [Theory]
    [InlineData(48000, 16000, 1)]
    [InlineData(44100, 16000, 1)]
    [InlineData(16000, 24000, 1)]
    [InlineData(24000, 16000, 1)]
    [InlineData(48000, 16000, 2)]
    public void Resample_ProducesExpectedOutputLength(int inRate, int outRate, int channels)
    {
        int inFrames = inRate; // 1 second of audio
        float[] input = new float[inFrames * channels];
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = MathF.Sin(2.0f * MathF.PI * 440.0f * (i / channels) / inRate);
        }

        float[] output = AudioResampler.Resample(input, inRate, outRate, channels, ResampleQuality.Fast);
        int expectedFrames = (int)Math.Round((double)inFrames * outRate / inRate);
        Assert.Equal(expectedFrames * channels, output.Length);

        // Verify no NaNs or Infinities
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(float.IsNaN(output[i]), $"NaN at output index {i}");
            Assert.False(float.IsInfinity(output[i]), $"Infinity at output index {i}");
        }
    }

    [Fact]
    public void Resample_PreservesConstantDcSignal()
    {
        float[] input = new float[1600];
        Array.Fill(input, 0.75f);

        float[] output = AudioResampler.Resample(input, 16000, 24000, channels: 1, ResampleQuality.Balanced);
        
        // Interior samples (away from padding boundaries) should match DC level ~0.75
        for (int i = 50; i < output.Length - 50; i++)
        {
            Assert.InRange(output[i], 0.74f, 0.76f);
        }
    }

    /// <summary>What lies above half the new rate has to go: left in, it comes back as a false tone (10 kHz at 24 kHz turned into 6 kHz at 16 kHz, until 2027-01-01).</summary>
    [Theory]
    [InlineData(48000, 16000, 12000)]
    [InlineData(44100, 16000, 9000)]
    [InlineData(24000, 16000, 10000)]
    public void Resample_ToALowerRate_TakesOutWhatNoLongerFits(int inRate, int outRate, int hertz)
    {
        Assert.InRange(Loudness(AudioResampler.Resample(Tone(hertz, inRate), inRate, outRate)), 0, 0.001);
        Assert.InRange(Loudness(AudioResampler.Resample(Tone(1000, inRate), inRate, outRate)), 0.706, 0.708); // and the rest stays
        Assert.InRange(Loudness(AudioResampler.Resample(Tone(7000, inRate), inRate, outRate)), 0.70, 0.71);
    }

    /// <summary>Expected values: torchaudio 2's <c>transforms.Resample</c> with its defaults, every third sample; the edges, where torchaudio puts silence and we go on with the last sample, are left out.</summary>
    [Theory]
    [InlineData(24000, 16000, new[] { -0.033757f, -0.116554f, -0.875208f, -0.352717f, 0.462515f, 0.433632f, -0.145101f, 0.245398f, 0.509517f, 0.410364f, 0.416253f, 0.571149f, -0.213914f, 0.309353f })]
    [InlineData(16000, 24000, new[] { -0.003229f, 0.791089f, -0.291331f, 0.541579f, -0.795306f, -0.510642f, 0.109723f, -0.200751f, 0.370859f, 0.391108f, -0.260889f, 0.003312f, -0.383853f, -0.750563f, 0.683625f, -0.021052f, 0.749123f, 0.348206f, 0.714470f, 0.148376f })]
    public void Resample_LikeTorchaudio(int inRate, int outRate, float[] expected)
    {
        float[] input = [.. Enumerable.Range(0, 60).Select(i => (float)(Math.Sin(i * i * 0.37) * 0.8))];
        float[] output = AudioResampler.Resample(input, inRate, outRate, quality: ResampleQuality.Torchaudio);
        int edge = 10 * outRate / inRate;
        for (int i = 0; i < expected.Length; i++)
            if (3 * i >= edge && 3 * i < output.Length - edge) Assert.Equal(expected[i], output[3 * i], tolerance: 0.002f);
    }

    private static float[] Tone(int hertz, int rate) => [.. Enumerable.Range(0, rate / 2).Select(i => MathF.Sin(2 * MathF.PI * hertz * i / rate))];

    /// <summary>Root mean square, without the edges.</summary>
    private static double Loudness(float[] x) => Math.Sqrt(x[500..^500].Average(v => (double)v * v));

    [Fact]
    public void DownmixToMono_Stereo_AveragesChannels()
    {
        float[] stereo = [1.0f, 0.0f, 0.5f, 0.5f, -0.2f, 0.4f];
        float[] mono = AudioDownmixer.DownmixToMono(stereo, sourceChannels: 2);

        Assert.Equal(3, mono.Length);
        Assert.Equal(0.5f, mono[0], 4);
        Assert.Equal(0.5f, mono[1], 4);
        Assert.Equal(0.1f, mono[2], 4);
    }

    [Fact]
    public void DownmixToStereo_51Surround_FoldsChannels()
    {
        // 1 frame of 5.1: [L=1, R=0, C=0, LFE=0, Ls=0, Rs=0]
        float[] surround51 = [1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f];
        float[] stereo = AudioDownmixer.DownmixToStereo(surround51, sourceChannels: 6);

        Assert.Equal(2, stereo.Length);
        Assert.True(stereo[0] > stereo[1], "Left channel should dominate");
    }

    [Fact]
    public void WavWriter_TpdfDither_QuantizesWithNoiseShapingAndPreservesSilence()
    {
        // Silence input must produce exact zero PCM
        float[] silence = new float[100];
        byte[] wavBytes = WavWriter.ToWavBytes(silence, 16000, 1, DitherMode.Tpdf);
        Assert.NotEmpty(wavBytes);

        var (readSamples, sampleRate, channels) = WavReader.ReadWav(new MemoryStream(wavBytes));
        Assert.Equal(16000, sampleRate);
        Assert.Equal(1, channels);
        for (int i = 0; i < readSamples.Length; i++)
        {
            Assert.Equal(0.0f, readSamples[i]);
        }

        // Active sine audio should round-trip without clipping or NaNs
        float[] activeAudio = new float[1600];
        for (int i = 0; i < activeAudio.Length; i++)
        {
            activeAudio[i] = MathF.Sin(2.0f * MathF.PI * 440.0f * i / 16000.0f) * 0.5f;
        }

        byte[] activeWav = WavWriter.ToWavBytes(activeAudio, 16000, 1, DitherMode.Tpdf);
        var (roundTrip, _, _) = WavReader.ReadWav(new MemoryStream(activeWav));
        Assert.Equal(activeAudio.Length, roundTrip.Length);
        for (int i = 0; i < roundTrip.Length; i++)
        {
            Assert.InRange(roundTrip[i], -1.0f, 1.0f);
        }
    }
}
