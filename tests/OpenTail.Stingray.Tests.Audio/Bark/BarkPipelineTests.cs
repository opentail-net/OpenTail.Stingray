using System.Diagnostics;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Bark;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark stage B7: the whole pipeline (text, semantic, coarse, fine, codec) on the real suno/bark-small checkpoint.
/// Checks the audio is finite, of plausible length and not silent. Intelligibility is checked separately by a speech
/// recogniser on the written WAV (see STINGRAY_BARK_OUT). Skips visibly when the checkpoint or vocab.txt is absent.
/// </summary>
public sealed class BarkPipelineTests
{
    private const string Text = "Hello there, this is a short test of speech synthesis.";

    [Fact]
    public void Synthesize_RealCheckpoint_GivesFiniteSpeechLengthAudio()
    {
        string dir = Environment.GetEnvironmentVariable("STINGRAY_BARK_DIR") ?? @"F:\_models\tts\bark-small";
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "pytorch_model.bin")) && File.Exists(Path.Combine(dir, "vocab.txt")),
            "Bark checkpoint directory not found (set STINGRAY_BARK_DIR).");

        var pipeline = BarkPipeline.Load(dir);
        var clock = Stopwatch.StartNew();
        int seed = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_BARK_SEED"), out int s) ? s : 0;
        float[] pcm = pipeline.Synthesize(Text, seed);
        clock.Stop();

        float peak = pcm.Max(s => MathF.Abs(s));
        Console.WriteLine($"bark: {pcm.Length} samples ({pcm.Length / (double)BarkCodec.SampleRate:F2} s), peak {peak:F4}, {clock.Elapsed.TotalSeconds:F1} s");
        Assert.All(pcm, s => Assert.True(float.IsFinite(s)));
        Assert.True(pcm.Length >= BarkCodec.SampleRate, "Bark output is shorter than one second for a sentence.");
        Assert.True(peak > 0.01f, $"Bark output is silent (peak {peak}).");

        string? outDir = Environment.GetEnvironmentVariable("STINGRAY_BARK_OUT");
        if (!string.IsNullOrEmpty(outDir))
            WavWriter.WriteWav(Path.Combine(outDir, $"bark-seed{seed}.wav"), pcm, BarkCodec.SampleRate);
    }
}
