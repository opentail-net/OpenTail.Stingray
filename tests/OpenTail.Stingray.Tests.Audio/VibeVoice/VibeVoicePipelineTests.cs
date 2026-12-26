using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio.VibeVoice;

/// <summary>How a text becomes a script of speakers, and a script a prompt.</summary>
public sealed class VibeVoiceScriptTests
{
    private static string Said(string script) => string.Join('|', VibeVoiceTtsPromptBuilder.ParseScript(script).Select(line => $"{line.Speaker}:{line.Text}"));

    [Theory]
    [InlineData("Hello there.\nHow are you?", "0:Hello there. How are you?")] // nobody named: one speaker
    [InlineData("Speaker 1: Hello.\nSpeaker 2: Hi!\nspeaker 1 : Bye.", "0:Hello.|1:Hi!|0:Bye.")]
    [InlineData("Speaker 7: Seven.\n\nSpeaker 3: Three.", "1:Seven.|0:Three.")] // the lowest number is the first speaker
    [InlineData("Speaker 0: Hello.\nand welcome.", "0:Hello. and welcome.")]
    [InlineData("Welcome.\nSpeaker 2: Hi.\nSpeaker 5:", "0:Welcome. Hi.")]
    [InlineData(" \n ", "")]
    public void AScript_IsReadLineByLine(string script, string lines) => Assert.Equal(lines, Said(script));

    [Fact]
    public void APrompt_HoldsAPlaceForEveryFrameOfAClip_AndEndsWithTheStart()
    {
        var texts = new List<string>();
        IEnumerable<int> Tokenize(string text) { texts.Add(text); return [texts.Count]; }
        int[] prompt = VibeVoiceTtsPromptBuilder.BuildPrompt(Tokenize, [new(0, "Hello."), new(1, "Hi!")], 2, 3);
        const int start = VibeVoiceTtsWeights.SpeechStart, end = VibeVoiceTtsWeights.SpeechEnd, speech = VibeVoiceTtsWeights.Speech;
        Assert.Equal([1, 2, 3, start, speech, speech, end, 4, 5, start, speech, speech, speech, end, 6, 7, 8, 9, 10, start], prompt);
        Assert.Equal([" Voice input:\n", " Speaker 0:", "\n", " Speaker 1:", "\n", " Text input:\n", " Speaker 0: Hello.\n", " Speaker 1: Hi!\n", " Speech output:\n"], texts.Skip(1));
        Assert.DoesNotContain(speech, VibeVoiceTtsPromptBuilder.BuildPrompt(Tokenize, [new(0, "Hello.")]));
    }
}

/// <summary>The whole pipeline on the released checkpoint: one speaker, two who copy clips, and the sound as it is made.</summary>
public sealed class VibeVoicePipelineRealWeightsTests : HeavyTestBase
{
    [Fact]
    public async Task Speaks_Alone_AsTwoWhoCopyClips_AndAsItIsMade()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/vibevoice-tts/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf");
        Assert.SkipUnless(path is not null, "vibevoice-1.5b-q8_0.gguf is not on this PC");
        using var pipeline = VibeVoicePipeline.Load(path!);

        string clip = Path.Combine(Path.GetTempPath(), $"vibevoice-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "The boats are coming home.", Seed = 1, Steps = 5 };
            float[] first = pipeline.Generate(request with { OutputPath = clip }).Samples;
            AssertSpeech(first, 0.8, 6);

            float[] two = pipeline.Generate(request with { Text = "Speaker 1: Are the boats home?\nSpeaker 2: Yes, all of them.", ReferenceAudioPath = $"{clip};{clip}" }).Samples;
            AssertSpeech(two, 1.5, 10);

            var parts = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(request, TestContext.Current.CancellationToken)) parts.Add(samples);
            Assert.True(parts.Count > 1);
            Assert.Equal(first, parts.SelectMany(s => s)); // the same seed, the same sound, whatever was said in between
            Assert.Throws<ArgumentException>(() => pipeline.Generate(request with { Text = string.Join('\n', Enumerable.Range(1, 5).Select(n => $"Speaker {n}: Hello.")) }));
        }
        finally { File.Delete(clip); }
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / 24000.0, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.003, 0.5);
    }
}
