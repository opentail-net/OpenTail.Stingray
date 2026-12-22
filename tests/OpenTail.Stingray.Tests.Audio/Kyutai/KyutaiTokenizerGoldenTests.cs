using OpenTail.Stingray.Audio.Kyutai;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// The Kyutai TTS text tokenizer against the reference: ids from the Python <c>sentencepiece</c> package 0.2.2 on the real
/// model file, each word encoded alone as <c>tts.py</c> does (recorded 2026-12-19). Skips visibly when the file is absent.
/// </summary>
public sealed class KyutaiTokenizerGoldenTests
{
    private static readonly (string Word, int[] Ids)[] Golden =
    [
        ("Hello", [5468]), ("there,", [384, 261]), ("this", [325]), ("is", [303]), ("a", [266]), ("short", [2070]),
        ("test", [1418]), ("of", [282]), ("speech", [260, 6990]), ("synthesis.", [2202, 3064, 263, 607, 264]),
        ("brown", [7289]), ("fox", [700, 2903]), ("jumps", [3213, 263]), ("lazy", [272, 5343]), ("dog.", [2734, 264]),
        ("don't", [411, 262, 277]), ("it's", [291, 262, 263]), ("Bonjour,", [483, 959, 261]), ("o\u00f9", [517]),
        ("\u00eates-vous", [914, 293, 902]), ("d\u00e9j\u00e0", [643]), ("l'\u00e9t\u00e9", [281, 262, 1951]),
        ("gar\u00e7on", [260, 3882]), ("na\u00efve", [335, 1859, 386]), ("2026", [260, 340, 302, 340, 477]),
        ("$5.99", [2048, 400, 264, 455, 455]), ("internationalisation", [572, 1048, 2901, 332]),
        ("antidisestablishmentarianism", [2285, 905, 263, 273, 5973, 297, 539, 1180, 2443]), ("Wow!", [3781, 884]),
        ("well-known", [602, 293, 7480]), ("\"quoted\"", [1237, 1407, 1010, 309, 7640]), ("A", [454]), ("I", [270]),
        ("\u00e9", [260, 349]), ("xylophone", [260, 800, 328, 818, 1666]), ("\u20ac", [260, 5680]),
        ("\u65e5\u672c", [260, 234, 155, 169, 234, 160, 176]), ("strengths", [767, 4445, 263]), ("...", [260, 645]),
        ("hello", [7514]),
    ];

    [Fact]
    public void Encode_MatchesTheSentencePiecePackage_WordByWord()
    {
        string dir = Environment.GetEnvironmentVariable("STINGRAY_KYUTAI_DIR") ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr";
        string path = Path.Combine(dir, "tokenizer_spm_8k_en_fr_audio.model");
        Assert.SkipUnless(File.Exists(path), "Kyutai text tokenizer not found (set STINGRAY_KYUTAI_DIR).");

        var tokenizer = SentencePieceUnigram.Load(File.ReadAllBytes(path));
        var wrong = Golden.Where(g => !tokenizer.Encode(g.Word).SequenceEqual(g.Ids))
            .Select(g => $"{g.Word}: expected [{string.Join(", ", g.Ids)}], got [{string.Join(", ", tokenizer.Encode(g.Word))}]").ToList();
        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
        // Byte-fallback ids decode back to the characters they came from.
        Assert.Equal("caf\u00e9 \u65e5\u672c \U0001F600!", tokenizer.Decode(tokenizer.Encode("caf\u00e9 \u65e5\u672c \U0001F600!")));
    }
}
