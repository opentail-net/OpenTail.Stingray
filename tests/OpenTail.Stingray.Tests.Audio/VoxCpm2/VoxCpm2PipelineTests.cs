using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.VoxCpm2;

namespace OpenTail.Stingray.Tests.Audio.VoxCpm2;

/// <summary>What the pipeline adds around the model: the voice description and the order of the numbers.</summary>
public sealed class VoxCpm2PipelineTests
{
    [Theory]
    [InlineData(null, "")]
    [InlineData("  ", "")]
    [InlineData("a young woman, gentle voice", "(a young woman, gentle voice)")]
    [InlineData("(slightly faster, cheerful tone)", "(slightly faster, cheerful tone)")]
    public void ADescription_StandsInBracketsBeforeTheText(string? instructions, string expected) =>
        Assert.Equal(expected, VoxCpm2Pipeline.Description(instructions));

    [Fact]
    public void Patches_AreFourFramesOfAllChannels_AndTurnBack()
    {
        float[] channels = [.. Enumerable.Range(0, 3 * 8).Select(i => (float)i)]; // 3 channels of 8 frames

        var patches = VoxCpm2Pipeline.ToPatches(channels, 3);

        Assert.Equal(2, patches.Length);
        Assert.Equal([4f, 12f, 20f], patches[1][0]); // frame 4 of each channel
        Assert.Equal(channels, VoxCpm2Pipeline.ToChannels(patches, 3));
    }
}

/// <summary>The whole pipeline on the released checkpoint: plain, by sentences, and copying a voice.</summary>
public sealed class VoxCpm2PipelineRealWeightsTests : HeavyTestBase
{
    [Fact]
    public async Task SpeaksWhole_BySentences_AndInTheVoiceOfAClip()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/voxcpm2/VoxCPM2-GGUF/voxcpm2-q8_0.gguf");
        Assert.SkipUnless(path is not null, "voxcpm2-q8_0.gguf is not on this PC");
        using var pipeline = VoxCpm2Pipeline.Load(path!);
        string clip = Path.Combine(Path.GetTempPath(), $"voxcpm2-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "The tide is turning.", Instructions = "an old man, deep slow voice", OutputPath = clip };
            var first = pipeline.Generate(request);
            Assert.Equal(48000, first.SampleRate);
            AssertSpeech(first.Samples, 0.8, 6);
            Assert.Equal(first.Samples, pipeline.Generate(request).Samples); // a seed gives the same sound, also after another request

            var sentences = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(new AudioGenerationRequest { Text = "The boats are home. It is quiet now." }, TestContext.Current.CancellationToken))
                sentences.Add(samples);
            Assert.Equal(2, sentences.Count);
            Assert.All(sentences, s => AssertSpeech(s, 0.5, 6));

            AssertSpeech(pipeline.Generate(new AudioGenerationRequest { Text = "Good night.", ReferenceAudioPath = clip, ReferenceText = "The tide is turning." }).Samples, 0.4, 4);
        }
        finally { File.Delete(clip); }
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / 48000.0, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.005, 0.5);
    }
}
