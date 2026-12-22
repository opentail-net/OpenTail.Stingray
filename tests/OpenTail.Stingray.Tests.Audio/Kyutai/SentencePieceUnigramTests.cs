using System.Text;
using OpenTail.Stingray.Audio.Kyutai;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Kyutai;

/// <summary>
/// The SentencePiece Unigram encoder (Kyutai TTS text front end). Hand-made models check segmentations that can be worked
/// out by hand; the real Kyutai model file checks the vocabulary and round trips (skips visibly when absent).
/// </summary>
public sealed class SentencePieceUnigramTests
{
    private const int TypeNormal = SentencePieceUnigram.TypeNormal;
    private const int TypeUnknown = SentencePieceUnigram.TypeUnknown;
    private const int TypeControl = SentencePieceUnigram.TypeControl;

    // Hand-made vocabulary. Ids: 0 <unk>, 1 <s>, 2 </s>, 3 <pad>, 4 "▁", 5 "▁hello", 6 "▁world", 7 "▁he",
    // 8 "h", 9 "e", 10 "l", 11 "o", 12 "w", 13 "r", 14 "d".
    private static readonly (string Text, float Score, int Type)[] SmallVocab =
    [
        ("<unk>", 0f, TypeUnknown),
        ("<s>", 0f, TypeControl),
        ("</s>", 0f, TypeControl),
        ("<pad>", 0f, TypeControl),
        ("\u2581", -4f, TypeNormal),
        ("\u2581hello", -2f, TypeNormal),
        ("\u2581world", -2.5f, TypeNormal),
        ("\u2581he", -4f, TypeNormal),
        ("h", -8f, TypeNormal),
        ("e", -8f, TypeNormal),
        ("l", -8f, TypeNormal),
        ("o", -8f, TypeNormal),
        ("w", -8f, TypeNormal),
        ("r", -8f, TypeNormal),
        ("d", -8f, TypeNormal),
    ];

    private static void WriteVarint(List<byte> o, ulong v)
    {
        while (v >= 0x80)
        {
            o.Add((byte)(v | 0x80));
            v >>= 7;
        }
        o.Add((byte)v);
    }

    private static void WriteTag(List<byte> o, int field, int wire) => WriteVarint(o, (ulong)((field << 3) | wire));

    private static void WriteBytes(List<byte> o, int field, byte[] payload)
    {
        WriteTag(o, field, 2);
        WriteVarint(o, (ulong)payload.Length);
        o.AddRange(payload);
    }

    private static byte[] PieceMessage(string text, float score, int type)
    {
        var o = new List<byte>();
        WriteBytes(o, 1, Encoding.UTF8.GetBytes(text));
        WriteTag(o, 2, 5);
        o.AddRange(BitConverter.GetBytes(score));
        WriteTag(o, 3, 0);
        WriteVarint(o, (ulong)type);
        return o.ToArray();
    }

    /// <summary>A ModelProto with the given pieces. modelType 1 is UNIGRAM; a non-empty charmap makes the file unsupported.</summary>
    private static byte[] ModelProto(IEnumerable<(string Text, float Score, int Type)> pieces, int modelType = 1, bool charmap = false)
    {
        var o = new List<byte>();
        foreach (var p in pieces)
            WriteBytes(o, 1, PieceMessage(p.Text, p.Score, p.Type));

        var trainer = new List<byte>();
        WriteTag(trainer, 3, 0);
        WriteVarint(trainer, (ulong)modelType);
        WriteTag(trainer, 40, 0);
        WriteVarint(trainer, 0);
        WriteTag(trainer, 41, 0);
        WriteVarint(trainer, 1);
        WriteTag(trainer, 42, 0);
        WriteVarint(trainer, 2);
        WriteTag(trainer, 43, 0);
        WriteVarint(trainer, 3);
        WriteBytes(o, 2, trainer.ToArray());

        var norm = new List<byte>();
        WriteBytes(norm, 1, Encoding.UTF8.GetBytes("identity"));
        if (charmap) WriteBytes(norm, 2, [1, 2, 3]);
        WriteTag(norm, 3, 0);
        WriteVarint(norm, 1);
        WriteTag(norm, 4, 0);
        WriteVarint(norm, 0);
        WriteBytes(o, 3, norm.ToArray());
        return o.ToArray();
    }

    [Fact]
    public void Encode_WholeWordIsOnePiece_WhenItBeatsSplittingIt()
    {
        // "▁hello" scores -2; "▁" + "h" + ... scores far lower, so the word is one piece.
        var sp = SentencePieceUnigram.Load(ModelProto(SmallVocab));
        Assert.Equal([5], sp.Encode("hello"));
        Assert.Equal([5, 6], sp.Encode("hello world"));
    }

    [Fact]
    public void Encode_UnknownCharactersFuseIntoOneUnknownId()
    {
        // "▁" (-4) then x, y, z are not in the vocabulary: one unknown id for the three characters.
        var sp = SentencePieceUnigram.Load(ModelProto(SmallVocab));
        Assert.Equal([4, 0], sp.Encode("xyz"));
    }

    [Fact]
    public void Decode_RoundTripsAndDropsControlSymbols()
    {
        var sp = SentencePieceUnigram.Load(ModelProto(SmallVocab));
        Assert.Equal("hello world", sp.Decode([5, 6]));
        Assert.Equal("hello", sp.Decode([1, 5, 2]));   // <s> and </s> are control symbols and are dropped
        Assert.Equal(string.Empty, sp.Decode([]));
    }

    [Fact]
    public void Encode_EmptyTextGivesNoPieces()
    {
        var sp = SentencePieceUnigram.Load(ModelProto(SmallVocab));
        Assert.Empty(sp.Encode(string.Empty));
    }

    [Fact]
    public void Load_RefusesUnsupportedConfigurations()
    {
        Assert.Throws<NotSupportedException>(() => SentencePieceUnigram.Load(ModelProto(SmallVocab, modelType: 2)));
        Assert.Throws<NotSupportedException>(() => SentencePieceUnigram.Load(ModelProto(SmallVocab, charmap: true)));
    }

    private static string? KyutaiModelPath()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_TEST_KYUTAI_SPM")
            ?? @"F:\_models\tts\kyutai-tts-1.6b-en_fr\tokenizer_spm_8k_en_fr_audio.model";
        return File.Exists(path) ? path : null;
    }

    [Fact]
    public void Kyutai_RealModel_HasTheExpectedConfiguration_AndRoundTripsEnglishAndFrench()
    {
        string? path = KyutaiModelPath();
        Assert.SkipUnless(path is not null, "Kyutai SentencePiece model not found (set STINGRAY_TEST_KYUTAI_SPM).");

        var sp = SentencePieceUnigram.Load(File.ReadAllBytes(path!));
        Assert.Equal(8000, sp.VocabSize);
        Assert.Equal(3, sp.PadId);   // matches the Kyutai config's existing_text_padding_id

        string[] sentences =
        [
            "Hello there, this is a short test of speech synthesis.",
            "The quick brown fox jumps over the lazy dog.",
            "Bonjour, ça va très bien ?",
            "Le train part à huit heures.",
            "It costs 2026 dollars, not 12.5.",
        ];
        foreach (string s in sentences)
        {
            int[] ids = sp.Encode(s);
            Assert.NotEmpty(ids);
            Assert.All(ids, id => Assert.InRange(id, 0, sp.VocabSize - 1));
            Assert.DoesNotContain(sp.UnkId, ids);
            Assert.Equal(s, sp.Decode(ids));
        }
    }
}
