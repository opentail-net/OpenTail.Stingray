
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The <c>flint</c> pre-tokenizer (llama.cpp 36d818e16, <c>llama-vocab.cpp</c> 286 to 290): a digit-run stage, a CJK stage, then one
/// alternation. The expected pieces below are derived by hand from those three regexes; no fixture is needed for them.
/// </summary>
public sealed class FlintPreTokenizerTests
{
    private static List<string> Split(string text)
    {
        Assert.True(PreTokenizerPatterns.TryResolve("flint", out var patterns));
        return PreTokenizerPatterns.Split(text, patterns);
    }

    [Fact]
    public void Flint_IsAKnownPreType()
    {
        Assert.Contains("flint", PreTokenizerPatterns.KnownPreTypes);
        Assert.True(PreTokenizerPatterns.TryResolve("flint", out _));
    }

    [Fact]
    public void Words_CarryTheLeadingSpaceOnTheNextWord()
    {
        Assert.Equal(new[] { "The", " capital", " of", " France", " is" }, Split("The capital of France is"));
    }

    [Fact]
    public void DigitRuns_SplitIntoGroupsOfThree()
    {
        Assert.Equal(new[] { "123", "456", "7" }, Split("1234567"));
    }

    [Fact]
    public void CjkRuns_StayTogether()
    {
        Assert.Equal(new[] { "漢字" }, Split("漢字"));
    }

    [Fact]
    public void CjkRun_IsSplitFromAFollowingLatinWord()
    {
        // The CJK stage is what separates the two; the final alternation would keep them together.
        Assert.Equal(new[] { "漢字", "abc" }, Split("漢字abc"));
    }

    [Fact]
    public void PunctuationAndNewline_JoinIntoOnePiece()
    {
        Assert.Equal(new[] { "Hi", "!!\n" }, Split("Hi!!\n"));
    }

    [Fact]
    public void DoubleSpaceBeforeAWord_LeavesOneSpaceAsItsOwnPiece()
    {
        Assert.Equal(new[] { "a", " ", " b" }, Split("a  b"));
    }

    [Fact]
    public void ReferenceProbe_SplitsIntoFivePieces()
    {
        // Matches the five ids llama-tokenize returns for this prompt on the flint slice (see FlintSliceTokenizerTests).
        Assert.Equal(5, Split("The capital of France is").Count);
    }
}

/// <summary>
/// Real-tokenizer check against the pinned reference: <c>llama-tokenize --ids</c> at 36d818e16 on the flint slice gives
/// <c>[630, 6963, 297, 9865, 332]</c> for "The capital of France is". Skips loudly when the slice is absent. Point
/// <c>STINGRAY_FLINT_SLICE</c> at the GGUF to run it.
/// </summary>
public sealed class FlintSliceTokenizerTests
{
    private static readonly string DefaultSlice = @"H:\_models\llm\flint-slice-l6-e32\flint-slice-l6-e32.gguf";

    [Fact]
    public void ProbePrompt_IdsEqualTheReference()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_FLINT_SLICE") ?? DefaultSlice;
        Assert.SkipUnless(File.Exists(path), "flint slice GGUF not present; set STINGRAY_FLINT_SLICE to run this check");

        using var model = GgufModel.Open(path);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        Assert.Equal(new[] { 630, 6963, 297, 9865, 332 }, tokenizer.Encode("The capital of France is").ToArray());
    }

    [Fact]
    public void ParityTexts_DigitsCjkPunctuationAndWhitespace_IdsEqualTheReference()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_FLINT_SLICE") ?? DefaultSlice;
        Assert.SkipUnless(File.Exists(path), "flint slice GGUF not present; set STINGRAY_FLINT_SLICE to run this check");

        using var model = GgufModel.Open(path);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        Assert.Equal(
            new[] { 10614, 220, 4051, 9470, 13465, 15, 299, 220, 2021, 13, 3158, 10800, 86856, 59029, 11, 375, 78193, 6, 1396, 6728, 25903 },
            tokenizer.Encode("Sum 1234567890 and 42. It's Don't DON'T café, 'quoted' -- ok?!").ToArray());
        Assert.Equal(
            new[] { 80890, 5515, 14070, 220, 4051, 1362, 220, 10429, 18661, 34747, 220, 927 },
            tokenizer.Encode("漢字abc 12345 ことば!!\n\n  end").ToArray());
        Assert.Equal(new[] { 64, 220, 286, 1889, 359, 67 }, tokenizer.Encode("a  b\tc\r\nd").ToArray());
    }
}
