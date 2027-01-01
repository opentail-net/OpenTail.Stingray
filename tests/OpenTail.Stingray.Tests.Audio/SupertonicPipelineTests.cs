using System.Runtime.InteropServices;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Supertonic;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Supertonic 3 on the released file. The fixture holds what the makers' own four ONNX files made of "The train leaves at six." in the voice F1 (ONNX Runtime 1.25.1): the characters, the seconds
/// (at the pace 1), the text's rows, the noise, the rows after eight steps, and half a second of the sound.
/// </summary>
public sealed class SupertonicPipelineTests : HeavyTestBase
{
    private const string Sentence = "The train leaves at six.";

    private static string Checkpoint()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/tts/supertonic-3/supertonic-3-orig.gguf");
        Assert.SkipUnless(path is not null, "supertonic-3-orig.gguf is not on this PC");
        return path!;
    }

    private static List<float[]> Reference()
    {
        ReadOnlySpan<byte> data = File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Audio/Fixtures/supertonic3-onnx.bin")!);
        var lists = new List<float[]>();
        while (data.Length > 0)
        {
            int bytes = 4 * MemoryMarshal.Read<int>(data);
            lists.Add(MemoryMarshal.Cast<byte, float>(data.Slice(4, bytes)).ToArray());
            data = data[(4 + bytes)..];
        }
        return lists;
    }

    private static void AssertMatch(string what, ReadOnlySpan<float> ours, float[] theirs)
    {
        Assert.Equal(theirs.Length, ours.Length);
        double noise = 0, signal = 0;
        for (int i = 0; i < theirs.Length; i++) (noise, signal) = (noise + Math.Pow(ours[i] - theirs[i], 2), signal + theirs[i] * (double)theirs[i]);
        double match = 10 * Math.Log10(signal / noise);
        TestContext.Current.TestOutputHelper?.WriteLine($"{what}: {match:F1} dB");
        Assert.True(match > 70, $"{what}: {match:F1} dB");
    }

    [Fact]
    public void EveryNetwork_GivesTheNumbersOfTheMakersOwn()
    {
        using var file = GgufModel.Open(Checkpoint());
        var reference = Reference();
        int[] ids = [.. reference[0].Select(id => (int)id)];
        Assert.Equal(ids, new SupertonicText(AudioCppEmbeddedFiles.Get(file, "onnx/unicode_indexer.json")).Encode(SupertonicText.Tidy(Sentence), "en"));

        var weights = new SupertonicWeights(file);
        var (style, pace) = SupertonicPipeline.ReadVoice(AudioCppEmbeddedFiles.Get(file, "voice_styles/F1.json"), "F1");
        Assert.Equal(reference[1][0], new SupertonicDuration(weights).Run(ids, pace), 1e-4f);
        AssertMatch("text", new SupertonicTextEncoder(weights).Run(ids, style), reference[2]);
        float[] latent = reference[3];
        new SupertonicFlow(weights).Run(latent, reference[2], style, steps: 8);
        AssertMatch("flow", latent, reference[4]);
        AssertMatch("sound", new SupertonicVocoder(weights).Decode(latent).AsSpan(12288, reference[5].Length), reference[5]);
    }

    [Fact]
    public async Task Speaks_InReadyVoices_AtTheAskedPace_AndPiecesOneByOne()
    {
        using var pipeline = SupertonicPipeline.Load(Checkpoint());
        Assert.Equal(["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"], pipeline.Voices);
        var request = new AudioGenerationRequest { Text = Sentence, Seed = 1 };
        float[] usual = pipeline.Generate(request).Samples, slow = pipeline.Generate(request with { Speed = 0.5f }).Samples, again = pipeline.Generate(request with { Voice = "f1" }).Samples;
        AssertSpeech(usual, 1.5, 2.5);
        Assert.Equal(usual, again);
        Assert.InRange(slow.Length / (double)usual.Length, 1.99, 2.01);
        AssertSpeech(pipeline.Generate(request with { Voice = "M2", Text = "Der Zug fährt um sechs.", Language = "de-DE", Steps = 5 }).Samples, 1, 4);

        var parts = new List<float[]>();
        await foreach (float[] samples in pipeline.GenerateStreamAsync(request with { Text = "The boats are home. ☀ The storm is here." }, TestContext.Current.CancellationToken)) parts.Add(samples);
        Assert.Equal(3, parts.Count); // with the pause in between
        Assert.All(parts[1], value => Assert.Equal(0f, value));
        AssertSpeech(parts[2], 0.5, 3);
        Assert.Empty(pipeline.Generate(request with { Text = " \n … " }).Samples);
        Assert.Throws<ArgumentException>(() => pipeline.Generate(request with { Voice = "Nobody" }));
        Assert.Throws<ArgumentException>(() => pipeline.Generate(request with { Language = "zh" }));
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / (double)SupertonicVocoder.SampleRate, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.01, 0.5);
    }
}
