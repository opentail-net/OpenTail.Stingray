using System.Linq;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Dia;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Dia;

/// <summary>
/// Dia with the real checkpoint. Skips visibly (xunit <c>Assert.SkipUnless</c>) when the folder or the DAC file is absent,
/// so an absent checkpoint can never pass as a check. Set <c>STINGRAY_TEST_DIA_DIR</c> and <c>STINGRAY_TEST_DAC_FILE</c> to
/// override the default locations.
/// </summary>
public sealed class DiaRealWeightsTests
{
    private static string? ModelDirectory()
    {
        string dir = Environment.GetEnvironmentVariable("STINGRAY_TEST_DIA_DIR") ?? @"F:\_models\tts\dia-1.6b-0626";
        return File.Exists(Path.Combine(dir, "model.safetensors.index.json")) ? dir : null;
    }

    private static string? DacFile()
    {
        string file = Environment.GetEnvironmentVariable("STINGRAY_TEST_DAC_FILE") ?? @"F:\_models\tts\parler-tts-mini-v1.safetensors";
        return File.Exists(file) ? file : null;
    }

    [Fact]
    public void Generate_ShortSentence_ProducesFiniteSpeechAtFortyFourKilohertz()
    {
        string? dir = ModelDirectory();
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_DIA_REAL") == "1", "set STINGRAY_RUN_DIA_REAL=1 to run the real Dia network (about 90 s).");
        Assert.SkipUnless(dir is not null, "Dia checkpoint folder not found (set STINGRAY_TEST_DIA_DIR).");
        string? dac = DacFile();
        Assert.SkipUnless(dac is not null, "DAC decoder file not found (set STINGRAY_TEST_DAC_FILE).");

        using DiaPipeline pipeline = DiaPipeline.Load(dir!, dac!);
        pipeline.MaxTokens = 400;   // about 4.6 s of audio at most; keeps the test bounded on the CPU
        AudioGenerationResult result = pipeline.Generate(new AudioGenerationRequest
        {
            Text = "[S1] Hello there, this is a short test of speech synthesis.",
            Seed = 1,
        });

        Assert.Equal(DiaPipeline.SampleRate, result.SampleRate);
        Assert.True(result.Samples.Length > DiaPipeline.SampleRate / 2, $"only {result.Samples.Length} samples");
        Assert.All(result.Samples, s => Assert.True(float.IsFinite(s)));
        float peak = result.Samples.Max(s => MathF.Abs(s));
        Assert.True(peak > 0.01f, $"silent output (peak {peak})");
    }

    /// <summary>
    /// The model card's two-speaker dialogue (the form Dia is trained on). A one-line prompt gave non-speech in the reference
    /// too (2026-12-19), so this is the text to judge intelligibility by. Uses the engine's own frame limit: a lower limit cut
    /// the last phrase short (2026-12-19, 1100 frames gave 12.6 s; the engine default gives 14.3 s and the full sentence).
    /// Writes the clip to the temp folder (or STINGRAY_TEST_DIA_WAV) for a Whisper check.
    /// </summary>
    [Fact]
    public void Generate_ModelCardDialogue_WritesClip()
    {
        string? dir = ModelDirectory();
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_DIA_REAL") == "1", "set STINGRAY_RUN_DIA_REAL=1 to run the real Dia network (several minutes).");
        Assert.SkipUnless(dir is not null, "Dia checkpoint folder not found (set STINGRAY_TEST_DIA_DIR).");
        string? dac = DacFile();
        Assert.SkipUnless(dac is not null, "DAC decoder file not found (set STINGRAY_TEST_DAC_FILE).");

        using DiaPipeline pipeline = DiaPipeline.Load(dir!, dac!);
        string wav = Environment.GetEnvironmentVariable("STINGRAY_TEST_DIA_WAV") ?? Path.Combine(Path.GetTempPath(), "dia-dialogue.wav");
        AudioGenerationResult result = pipeline.Generate(new AudioGenerationRequest
        {
            Text = "[S1] Dia is an open weights text to dialogue model. [S2] You get full control over scripts and voices. " +
                   "[S1] Wow. Amazing. (laughs) [S2] Try it now on Git hub or Hugging Face.",
            Seed = 1,
            OutputPath = wav,
        });
        Console.WriteLine($"[DIA-DIALOGUE] samples={result.Samples.Length} seconds={result.Samples.Length / (double)DiaPipeline.SampleRate:F2} wav={wav}");
        Assert.True(result.Samples.Length > DiaPipeline.SampleRate, $"only {result.Samples.Length} samples");
        Assert.All(result.Samples, s => Assert.True(float.IsFinite(s)));
    }
}
