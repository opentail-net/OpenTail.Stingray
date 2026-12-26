using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.MossTts;

namespace OpenTail.Stingray.Tests.Audio.MossTts;

/// <summary>The whole pipeline on the released checkpoint: plain, by sentences, and copying a clip.</summary>
public sealed class MossTtsPipelineRealWeightsTests : HeavyTestBase
{
    [Fact]
    public async Task Speaks_BySentences_AndCopiesAClip()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/moss-tts-nano/MOSS-TTS-Nano-100M-GGUF/moss-tts-nano-100m-q8_0.gguf");
        Assert.SkipUnless(path is not null, "moss-tts-nano-100m-q8_0.gguf is not on this PC");
        using var pipeline = MossTtsPipeline.Load(path!);
        Assert.Equal(48000, pipeline.DefaultSampleRate);

        string clip = Path.Combine(Path.GetTempPath(), $"moss-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "The tide is turning, and the boats are coming home.", Seed = 1 };
            float[] first = pipeline.Generate(request with { OutputPath = clip }).Samples;
            AssertSpeech(first, 1.5, 8);
            Assert.Equal(first, pipeline.Generate(request).Samples); // a seed gives the same sound
            Assert.NotEqual(first, pipeline.Generate(request with { Seed = 2 }).Samples);
            float[] copy = pipeline.Generate(request with { ReferenceAudioPath = clip }).Samples;
            AssertSpeech(copy, 1.5, 8);
            Assert.NotEqual(first, copy);

            var sentences = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(request with { Text = "The boats are home now. It is quiet in the harbour." }, TestContext.Current.CancellationToken)) sentences.Add(samples);
            Assert.Equal(2, sentences.Count);
            Assert.All(sentences, s => AssertSpeech(s, 0.7, 8));
        }
        finally { File.Delete(clip); }
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / 48000.0, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.005, 0.5);
    }
}
