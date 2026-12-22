using OpenTail.Stingray.Audio.Kyutai;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>Diagnostics of one real Kyutai synthesis (prints only; run with STINGRAY_RUN_KYUTAI_E2E=1).</summary>
public sealed class KyutaiDiagnosticTests
{
    [Fact]
    public void Inspect_TextAndAudioStructure()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_KYUTAI_E2E") == "1", "set STINGRAY_RUN_KYUTAI_E2E=1.");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_DIR") ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr";
        string voice = Path.Combine(dir, "voices", "ex01-ex02_default_001_channel1_168s.wav.1e68beda@240.safetensors");
        using var pipeline = KyutaiTtsPipeline.Load(dir);
        var (samples, result) = pipeline.Synthesize("Hello there, this is a short test of speech synthesis.", voice, new Random(1));

        Console.WriteLine("[KY-DIAG] transcript: " + string.Join(" | ", result.Transcript.Select(t => $"{t.Word}@{t.Step}")));
        Console.WriteLine($"[KY-DIAG] endStep={result.EndStep} frames={result.Frames.Count} samples={samples.Length}");
        var textOut = result.Frames.Select(f => f[0] % KyutaiTtsConstants.TokenCard).ToArray();
        Console.WriteLine("[KY-DIAG] text outputs (first 60): " + string.Join(" ", textOut.Take(60)));
        int newWord = textOut.Count(t => t == 0), pad = textOut.Count(t => t == 3);
        Console.WriteLine($"[KY-DIAG] new-word={newWord} pad={pad} other={textOut.Length - newWord - pad}");
        for (int f = 0; f < 4; f++)
            Console.WriteLine($"[KY-DIAG] frame {f} audio: " + string.Join(" ", result.Frames[f + 16].Skip(1).Take(12)));
        var all = result.Frames.SelectMany(f => f.Skip(1)).ToArray();
        Console.WriteLine($"[KY-DIAG] audio codes: min={all.Min()} max={all.Max()} negatives={all.Count(v => v < 0)} distinct={all.Distinct().Count()}");
    }
}
