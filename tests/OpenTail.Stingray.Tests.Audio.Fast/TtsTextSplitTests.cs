namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>A text too long for a speech model is read in pieces: nothing lost, nothing out of order, and cut where a reader would pause.</summary>
public sealed class TtsTextSplitTests
{
    [Theory]
    [InlineData("Short.", 40, "Short.")]
    [InlineData("One two. Three four! Five six? Seven.", 20, "One two. Three four!|Five six? Seven.")]
    [InlineData("First part of it, second part of it, third.", 20, "First part of it,|second part of it,|third.")]
    [InlineData("one two three four five six", 10, "one two|three four|five six")]
    [InlineData("abcdefghijkl", 5, "abc|def|ghi|jkl")]
    [InlineData("Hi. abcdefghij, no", 6, "Hi.|abcde|fghij,|no")]
    public void SplitToFit_KeepsEveryWord_InPiecesThatFit(string text, int limit, string expected)
    {
        var pieces = TtsStreamingHelper.SplitToFit(text, piece => piece.Length <= limit);
        Assert.All(pieces, piece => Assert.InRange(piece.Length, 1, limit));
        Assert.Equal(text.Replace(" ", ""), string.Concat(pieces).Replace(" ", ""));
        Assert.Equal(expected.Split('|'), pieces);
    }
}
