using System.Text.Json;
using OpenTail.Stingray.Audio;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Gemma4AudioPreprocessorTests
{
    private static JsonDocument Fixture(string suffix)
    {
        var assembly = typeof(Gemma4AudioPreprocessorTests).Assembly;
        string name = assembly.GetManifestResourceNames().Single(n => n.EndsWith(suffix, StringComparison.Ordinal));
        using var stream = assembly.GetManifestResourceStream(name)!;
        return JsonDocument.Parse(stream);
    }

    [Theory]
    [InlineData("audio-frontend.json", false)]
    [InlineData("audio-frontend-llama-clamp.json", true)]
    public void MelMatchesIndependentReference(string file, bool clamp)
    {
        var policy = clamp ? Gemma4AudioLogPolicy.LlamaClampFloor : Gemma4AudioLogPolicy.HuggingFaceAddFloor;
        using var fixture = Fixture(file);
        float tolerance = fixture.RootElement.GetProperty("absolute_tolerance").GetSingle();
        foreach (var item in fixture.RootElement.GetProperty("cases").EnumerateArray())
        {
            float[] samples = item.GetProperty("samples").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            float[] expected = item.GetProperty("expected_mel").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            var (mel, frames) = Gemma4AudioPreprocessor.ComputeMelSpectrogram(samples, policy);
            Assert.Equal(item.GetProperty("expected_frames").GetInt32(), frames);
            Assert.Equal(expected.Length, mel.Length);
            for (int i = 0; i < mel.Length; i++)
                Assert.InRange(Math.Abs(mel[i] - expected[i]), 0, tolerance);
            Assert.Equal(item.GetProperty("expected_tokens_valid").GetInt32(),
                Gemma4AudioPreprocessor.ComputeAudioTokenCount(samples, padToMultiple: false));
            Assert.Equal(item.GetProperty("expected_tokens_padded").GetInt32(),
                Gemma4AudioPreprocessor.ComputeAudioTokenCount(samples));
        }
    }

    [Fact]
    public void ResamplingMatchesTorchaudioReference()
    {
        using var fixture = Fixture("audio-resampler.json");
        float tolerance = fixture.RootElement.GetProperty("absolute_tolerance").GetSingle();
        foreach (var item in fixture.RootElement.GetProperty("cases").EnumerateArray())
        {
            float[] samples = item.GetProperty("samples").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            float[] expected = item.GetProperty("expected").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            float[] actual = Gemma4AudioResampler.Resample(samples, item.GetProperty("source_rate").GetInt32(), 16000);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < actual.Length; i++)
                Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, tolerance);
        }
    }

    [Fact]
    public void PreparePadsFeaturesButRetainsValidTokenCount()
    {
        var features = Gemma4AudioPreprocessor.Prepare(new float[321], 16000);
        Assert.Equal(2, features.Frames); // 384 samples after padding
        Assert.Equal(1, features.ValidTokens);
        Assert.Equal(features.Frames * 128, features.Mel.Length);
        Assert.All(features.Mel, x => Assert.Equal((float)Math.Log(0.001), x));
        Assert.Throws<InvalidDataException>(() => Gemma4AudioPreprocessor.Prepare(new float[160], 16000));
        Assert.Throws<InvalidDataException>(() => Gemma4AudioPreprocessor.Prepare([float.NaN], 16000));
        Assert.Throws<ArgumentOutOfRangeException>(() => Gemma4AudioPreprocessor.Prepare(new float[320], 0));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Gemma4AudioPreprocessor.ComputeMelSpectrogram(new float[320], (Gemma4AudioLogPolicy)99));
    }
}
