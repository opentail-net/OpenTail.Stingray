using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Kyutai;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// Kyutai TTS on the real checkpoint. The script split runs whenever the tokenizer file is present. The full synthesis is
/// slow on the CPU, so it runs only with <c>STINGRAY_RUN_KYUTAI_E2E=1</c>; it writes the WAV to
/// <c>STINGRAY_KYUTAI_WAV</c> (default: the temp folder) for the Whisper round trip.
/// </summary>
public sealed class KyutaiEndToEndTests
{
    private static string Dir() => Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_DIR") ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr";

    [Fact]
    public void ScriptSplit_WithTheRealTokenizer_GivesOneEntryPerWordWithTheMainSpeakerFirst()
    {
        string spm = Path.Combine(Dir(), "tokenizer_spm_8k_en_fr_audio.model");
        Assert.SkipUnless(File.Exists(spm), "Kyutai tokenizer not found (set STINGRAY_KYUTAI_DIR).");
        var tokenizer = SentencePieceUnigram.Load(File.ReadAllBytes(spm));

        var entries = KyutaiScript.ToEntries(tokenizer, "Hello there, this is");
        Assert.Equal(["Hello", "there,", "this", "is"], entries.Select(e => e.Text).ToArray());
        Assert.Equal(KyutaiTtsConstants.Main, entries[0].Tokens[0]);
        Assert.All(entries.Skip(1), e => Assert.NotEqual(KyutaiTtsConstants.Main, e.Tokens[0]));
        // Padding between words is the token count (padding_between = 1).
        Assert.All(entries, e => Assert.Equal(e.Tokens.Length, e.Padding));
    }

    [Fact]
    public void Synthesize_OneSentence_GivesNonSilentAudioAtTwentyFourKilohertz()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_KYUTAI_E2E") == "1",
            "set STINGRAY_RUN_KYUTAI_E2E=1 to run the full Kyutai synthesis (slow on the CPU).");
        string voice = Path.Combine(Dir(), "voices", "ex01-ex02_default_001_channel1_168s.wav.1e68beda@240.safetensors");
        Assert.SkipUnless(File.Exists(voice), "Kyutai voice file not found.");

        using var pipeline = KyutaiTtsPipeline.Load(Dir());
        var (samples, result) = pipeline.Synthesize("Hello there, this is a short test of speech synthesis.", voice, new Random(1));

        Assert.NotEmpty(samples);
        Assert.All(samples, s => Assert.True(float.IsFinite(s)));
        float peak = samples.Max(s => MathF.Abs(s));
        Assert.True(peak > 0.01f, $"silent output (peak {peak})");

        string wav = Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_WAV") ?? Path.Combine(Path.GetTempPath(), "kyutai-e2e.wav");
        new AudioGenerationResult(samples, KyutaiTtsPipeline.SampleRate).SaveWav(wav);
        Console.WriteLine($"[KYUTAI-E2E] frames={result.Frames.Count} endStep={result.EndStep} samples={samples.Length} wav={wav}");
    }
}
