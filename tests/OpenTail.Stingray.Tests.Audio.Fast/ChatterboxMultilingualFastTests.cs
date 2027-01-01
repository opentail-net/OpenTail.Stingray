using OpenTail.Stingray.Audio.Chatterbox;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>The parts of the original Chatterbox that need no weights.</summary>
public sealed class ChatterboxMultilingualFastTests
{
    /// <summary>Expected values: Python 3.14's <c>unicodedata.normalize("NFKD", ...)</c>, Unicode 16.0.</summary>
    [Theory]
    [InlineData("plain", "plain")]
    [InlineData("é", "e\u0301")]
    [InlineData("한국", "\u1112\u1161\u11AB\u1100\u116E\u11A8")]
    [InlineData("가", "\u1100\u1161")]
    [InlineData("ﬁ…½", "fi...1\u20442")]
    [InlineData("が", "か\u3099")]
    [InlineData("a\u0301\u0323", "a\u0323\u0301")] // marks of two classes change places
    [InlineData("a\u0301\u0300", "a\u0301\u0300")] // marks of one class do not
    [InlineData("𝐀", "A")]
    public void Nfkd_MatchesUnicode(string text, string expected) => Assert.Equal(expected, UnicodeDecomposition.Nfkd(text));

    [Theory]
    [InlineData("wait… “really” —  it’s: fine", "wait,  \"really\" - it's, fine.")]
    [InlineData("  Hello  there ", "Hello there.")]
    [InlineData("你好。", "你好。")]
    [InlineData("Is it?", "Is it?")]
    public void Tidy_MakesPunctuationPlain(string text, string expected) => Assert.Equal(expected, ChatterboxLetters.Tidy(text));

    [Theory]
    [InlineData("ΣΟΦΌΣ", "σοφός")]
    [InlineData("İZ", "i\u0307z")]
    [InlineData("ЕЩЁ Ü", "ещё ü")]
    public void Small_FollowsPython(string text, string expected) => Assert.Equal(expected, ChatterboxLetters.Small(text));

    [Theory]
    [InlineData(null, "en")]
    [InlineData("de-DE", "de")]
    [InlineData("PT_br", "pt")]
    public void Language_IsTheFirstPart(string? language, string expected) => Assert.Equal(expected, ChatterboxLetters.Language(language));

    [Fact]
    public void Language_ThatTheModelDoesNotSpeak_IsRefused() => Assert.Throws<ArgumentException>(() => ChatterboxLetters.Language("fa"));

    /// <summary>Expected values: transformers' <c>_compute_llama3_parameters</c> with the maker's settings, as plain frequency over stretched frequency.</summary>
    [Fact]
    public void PositionFactors_StretchOnlyTheSlowWaves()
    {
        float[] factors = ChatterboxT3Weights.PositionFactors();
        Assert.Equal(32, factors.Length);
        Assert.Equal(1f, factors[0]);
        Assert.Equal(8f, factors[^1]);
        Assert.All(factors.Zip(factors.Skip(1)), p => Assert.True(p.First <= p.Second));
    }

    /// <summary>Expected values: the maker's <c>get_num_wins</c> with its defaults (a stretch of 160 frames every 77, a last one that is filled to 80%).</summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(193, 1)]
    [InlineData(204, 1)]
    [InlineData(205, 2)]
    [InlineData(237, 2)]
    [InlineData(1001, 12)]
    public void VoiceEncoder_CutsTheClipAsTheMakerDoes(int frames, int stretches) => Assert.Equal(stretches, ChatterboxVoiceEncoder.Stretches(frames));

    [Fact]
    public void VoiceEncoder_LeavesOutTheQuietBeforeAndAfter()
    {
        float[] clip = [.. new float[8000], .. Enumerable.Range(0, 8000).Select(i => MathF.Sin(i)), .. new float[8000]];
        (int start, int length) = ChatterboxVoiceEncoder.Loud(clip).GetOffsetAndLength(clip.Length);
        Assert.InRange(start, 7000, 8000);
        Assert.InRange(start + length, 16000, 17500);
    }
}
