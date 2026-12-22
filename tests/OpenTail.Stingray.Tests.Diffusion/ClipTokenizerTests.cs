using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class ClipTokenizerTests
{
    private static readonly string? s_path = new[]
    {
        @"F:\_models\diffusion\clip_tokenizer.json",
        @"C:\Git-Public\OpenTail.Stingray\models\clip_tokenizer.json",
    }.FirstOrDefault(File.Exists);

    /// <summary>Expected ids: Hugging Face <c>tokenizers</c> on the same tokenizer.json, 2026-12-22.</summary>
    [Theory]
    [InlineData("a red apple on a wooden table", new[] { 320, 736, 3055, 525, 320, 9057, 2175 })]
    [InlineData("8k photo, 35mm", new[] { 279, 330, 1125, 267, 274, 276, 2848 })]
    [InlineData("don't stop, it's 1999", new[] { 847, 713, 1691, 267, 585, 568, 272, 280, 280, 280 })]
    [InlineData("a caf\u00e9 in M\u00fcnchen", new[] { 320, 15304, 530, 41235, 8983 })]
    [InlineData("a \U0001f98a fox!!! (detailed:1.2)", new[] { 320, 6040, 488, 3240, 995, 263, 12609, 281, 272, 269, 273, 264 })]
    [InlineData("snow_white  \n castle", new[] { 2583, 318, 1579, 3540 })]
    [InlineData("\u65e5\u672c \u306e \u5bfa", new[] { 39121, 19277, 361, 4813, 362, 161, 107, 374 })]
    public void Tokenize_MatchesTheReferenceTokenizer(string prompt, int[] expected)
    {
        Assert.SkipWhen(s_path is null, "clip_tokenizer.json not found");
        int[] ids = ClipTokenizer.FromFile(s_path).Tokenize(prompt);

        Assert.Equal(ClipTokenizer.MaxLen, ids.Length);
        Assert.Equal(ClipTokenizer.BosToken, ids[0]);
        Assert.Equal(expected, ids[1..(expected.Length + 1)]);
        Assert.All(ids[(expected.Length + 1)..], id => Assert.Equal(ClipTokenizer.EosToken, id));
    }
}
