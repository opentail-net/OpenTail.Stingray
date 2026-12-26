using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.HiggsAudio;

namespace OpenTail.Stingray.Tests.Audio.HiggsAudio;

/// <summary>What the pipeline adds around the model: a manner of speaking by name.</summary>
public sealed class HiggsPipelineTests
{
    [Theory]
    [InlineData(null, null, "")]
    [InlineData("af_heart", null, "")] // the request's default, a Kokoro name
    [InlineData("whispering", null, "<|style:whispering|>")]
    [InlineData("af_heart", "Elation, speed_slow.", "<|emotion:elation|><|prosody:speed_slow|>")]
    public void AManner_BecomesTheMakersTags(string? voice, string? instructions, string tags) => Assert.Equal(tags, HiggsPipeline.Manner(voice, instructions));

    [Fact]
    public void AnythingElse_IsRefused_WithTheChoices()
    {
        var refused = Assert.Throws<ArgumentException>(() => HiggsPipeline.Manner("emily", null));
        Assert.Contains("'emily'", refused.Message);
        Assert.Contains("whispering", refused.Message);
        Assert.Contains("speed_very_slow", refused.Message);
    }

    [Fact]
    public void APieceWhoseSpeechDoesNotEnd_IsSaidAgainInHalves_UntilItIsShort()
    {
        const string text = "one two three four five six seven eight";
        var tried = new List<string>();
        (string, bool) Say(string piece) { tried.Add(piece); return (piece, piece.Length < 12); }
        string[] said = [.. TtsStreamingHelper.SayWhole(text, 8, Say)];
        Assert.Equal(text, string.Join(' ', said));
        Assert.All(said, piece => Assert.True(piece.Length < 12));
        Assert.Equal(text, tried[0]);
        Assert.Equal([text], TtsStreamingHelper.SayWhole(text, 1000, Say)); // already short: kept as it is
    }
}

/// <summary>The whole pipeline on the released checkpoint: plain, in a manner, by sentences, and copying a clip.</summary>
public sealed class HiggsPipelineRealWeightsTests : HeavyTestBase
{
    [Fact]
    public async Task Speaks_InAManner_BySentences_AndCopiesAClip()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/higgs_audio_tts/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf");
        Assert.SkipUnless(path is not null, "higgs-audio-v3-tts-4b-q8_0.gguf is not on this PC");
        using var pipeline = HiggsPipeline.Load(path!);

        string clip = Path.Combine(Path.GetTempPath(), $"higgs-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "The boats are coming home.", Seed = 1 };
            float[] first = pipeline.Generate(request with { OutputPath = clip }).Samples;
            AssertSpeech(first, 0.8, 5);
            Assert.NotEqual(first, pipeline.Generate(request with { Instructions = "whispering" }).Samples);
            float[] copy = pipeline.Generate(request with { ReferenceAudioPath = clip, ReferenceText = request.Text }).Samples;
            AssertSpeech(copy, 0.8, 5);
            Assert.NotEqual(first, copy);

            // The second sentence goes on in the voice of the first, which the model has not read yet; the third finds it in memory.
            var sentences = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(request with { Text = "The boats are home now. It is quiet in the harbour. Good night." }, TestContext.Current.CancellationToken)) sentences.Add(samples);
            Assert.Equal(3, sentences.Count);
            Assert.All(sentences, s => AssertSpeech(s, 0.4, 6));
            Assert.Equal(first, pipeline.Generate(request).Samples); // a seed gives the same sound, whatever was said before
        }
        finally { File.Delete(clip); }
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / 24000.0, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.003, 0.5);
    }
}
