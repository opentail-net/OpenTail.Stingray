using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Writes a sentence for listening to the file that VV_OUT names, with the seed in VV_SEED. <c>stingray tts -e vibevoice</c> does the same.</summary>
public sealed class VibeVoiceTtsGenerateWavDebugTest : HeavyTestBase
{
    [Fact]
    public void Generate_RealVibeVoiceTtsWav()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/vibevoice-tts/VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf"), wav = Environment.GetEnvironmentVariable("VV_OUT");
        Assert.SkipUnless(path != null, "vibevoice-1.5b-q8_0.gguf not found");
        Assert.SkipUnless(wav != null, "VV_OUT names no file");
        using var pipeline = VibeVoicePipeline.Load(path!);
        var said = pipeline.Generate(new AudioGenerationRequest
        {
            Text = "Speaker 1: Hello there, this is a real end to end test of speech synthesis.",
            Seed = int.TryParse(Environment.GetEnvironmentVariable("VV_SEED"), out int seed) ? seed : null,
            OutputPath = wav,
        });
        Assert.NotEmpty(said.Samples);
        Console.WriteLine($"Wrote {wav}, {said.Duration.TotalSeconds:F2}s");
    }
}
