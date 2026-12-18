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
        string dir = Environment.GetEnvironmentVariable("STINGRAY_TEST_DIA_DIR") ?? @"F:\_models\dia-1.6b-0626";
        return File.Exists(Path.Combine(dir, "model.safetensors.index.json")) ? dir : null;
    }

    private static string? DacFile()
    {
        string file = Environment.GetEnvironmentVariable("STINGRAY_TEST_DAC_FILE") ?? @"F:\_models\parler-tts-mini-v1.safetensors";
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
}
