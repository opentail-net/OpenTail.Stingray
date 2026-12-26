using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.NeuTts;

namespace OpenTail.Stingray.Tests.Audio.NeuTts;

/// <summary>What the pipeline adds around the model: how a request names a speaker and a mood.</summary>
public sealed class NeuTtsPipelineTests
{
    [Theory]
    [InlineData(null, null, "emily", "neutral")]
    [InlineData("af_heart", null, "emily", "neutral")] // the request's default, a Kokoro name
    [InlineData("Paul", null, "paul", "neutral")]
    [InlineData("paul happy", null, "paul", "happy")]
    [InlineData("sad, sophie", null, "sophie", "sad")]
    [InlineData("steven", "surprised", "steven", "surprised")]
    [InlineData("af_heart", "Angry.", "emily", "angry")]
    public void AVoice_IsASpeaker_AMood_OrBoth(string? voice, string? instructions, string speaker, string mood) =>
        Assert.Equal((speaker, mood), NeuTtsPipeline.ParseVoice(voice, instructions));

    [Theory]
    [InlineData("bella", null)]
    [InlineData("paul emily", null)]
    [InlineData("paul", "speak slowly")]
    public void AnythingElse_IsRefused_WithTheChoices(string voice, string? instructions)
    {
        var refused = Assert.Throws<ArgumentException>(() => NeuTtsPipeline.ParseVoice(voice, instructions));
        Assert.Contains("steven", refused.Message);
        Assert.Contains("fearful", refused.Message);
    }
}

/// <summary>The whole pipeline on the released checkpoint.</summary>
public sealed class NeuTtsPipelineRealWeightsTests : HeavyTestBase
{
    [Fact]
    public async Task SpeaksWithEverySpeaker_InAMood_AndBySentences()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/neutts/NeuTTS-2E-GGUF/neutts-2e-orig.gguf");
        Assert.SkipUnless(path is not null, "neutts-2e-orig.gguf is not on this PC");
        using var pipeline = NeuTtsPipeline.Load(path!);

        var request = new AudioGenerationRequest { Text = "The tide is turning, and the boats are coming home." };
        float[] first = pipeline.Generate(request).Samples;
        AssertSpeech(first, 1, 8);
        Assert.Equal(first, pipeline.Generate(request).Samples); // a seed gives the same sound, also after another request
        foreach (string speaker in NeuTtsPipeline.Speakers) AssertSpeech(pipeline.Generate(request with { Voice = speaker }).Samples, 1, 8);
        Assert.NotEqual(first, pipeline.Generate(request with { Instructions = "happy" }).Samples);

        var sentences = new List<float[]>();
        await foreach (float[] samples in pipeline.GenerateStreamAsync(request with { Text = "The boats are home now. It is quiet in the harbour." }, TestContext.Current.CancellationToken)) sentences.Add(samples);
        Assert.Equal(2, sentences.Count);
        Assert.All(sentences, s => AssertSpeech(s, 0.9, 8));
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / 24000.0, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.005, 0.5);
    }
}
