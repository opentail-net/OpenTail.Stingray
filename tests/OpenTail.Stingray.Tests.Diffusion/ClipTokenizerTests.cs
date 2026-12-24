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

    /// <summary>A long prompt comes back whole, 75 tokens to a block, each block between its own start and end token.</summary>
    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 1)]
    [InlineData(75, 1)]
    [InlineData(76, 2)]
    [InlineData(150, 2)]
    [InlineData(151, 3)]
    public void TokenizeChunks_KeepsTheWholePrompt(int words, int blocks)
    {
        const int Red = 736, Apple = 3055;
        string file = Path.GetTempFileName();
        File.WriteAllText(file, $$$"""{"model":{"vocab":{"a</w>":{{{Red}}},"b</w>":{{{Apple}}}},"merges":[]}}""");
        var tokenizer = ClipTokenizer.FromFile(file);
        File.Delete(file);
        int[] expected = [.. Enumerable.Range(0, words).Select(i => i % 3 == 0 ? Red : Apple)];
        string prompt = string.Join(' ', expected.Select(id => id == Red ? "a" : "b"));

        var chunks = tokenizer.TokenizeChunks(prompt);

        Assert.Equal(blocks, chunks.Count);
        Assert.Equal(expected, chunks.SelectMany(c => c[1..^1]).Take(words));
        Assert.All(chunks.SelectMany(c => c[1..^1]).Skip(words), id => Assert.Equal(ClipTokenizer.EosToken, id));
        Assert.All(chunks, c =>
        {
            Assert.Equal(ClipTokenizer.MaxLen, c.Length);
            Assert.Equal(ClipTokenizer.BosToken, c[0]);
            Assert.Equal(ClipTokenizer.EosToken, c[^1]);
        });
        Assert.Equal(chunks[0], tokenizer.Tokenize(prompt));
    }

    /// <summary>Models in a folder of their own share the tokenizer one folder up; one beside the model goes first.</summary>
    [Theory]
    [InlineData(true, true, "lightning")]
    [InlineData(true, false, "lightning")]
    [InlineData(false, true, "models")]
    [InlineData(false, false, "lightning")] // In neither: the place to put it, for the error.
    public void FileFor_LooksBesideTheModel_ThenOneFolderUp(bool beside, bool above, string expectedFolder)
    {
        string root = Directory.CreateTempSubdirectory("stingray-clip-").FullName;
        try
        {
            string models = Path.Combine(root, "models"), own = Path.Combine(models, "lightning");
            Directory.CreateDirectory(own);
            if (beside) File.WriteAllText(Path.Combine(own, "clip_tokenizer.json"), "{}");
            if (above) File.WriteAllText(Path.Combine(models, "clip_tokenizer.json"), "{}");

            string file = ClipTokenizer.FileFor(Path.Combine(own, "model.safetensors"));

            Assert.Equal(Path.Combine(expectedFolder == "models" ? models : own, "clip_tokenizer.json"), file);
        }
        finally { Directory.Delete(root, true); }
    }
}
