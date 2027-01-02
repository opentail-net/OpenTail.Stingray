
namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Real structural test for <see cref="QwenTtsTalkerPromptBuilder"/>'s explicit-language prompt
/// path (`[think, think_bos, languageId, think_eos, codec_pad]` codec prefix, 5 rows, vs. the
/// auto-language case's 4-row `[nothink, think_bos, think_eos, codec_pad]`), added this session
/// alongside the auto-only base prompt. Uses the real GGUF language table
/// (`qwen3-tts.codec.language_ids`/`language_names`).
/// </summary>
public sealed class QwenTtsTalkerLanguagePromptTests : HeavyTestBase
{
    private static string? FindRepoFile(string relativePath) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel(relativePath);


    [Fact]
    public void ReadLanguageTable_RealMetadata_ContainsEnglishAndChinese()
    {
        string? modelPath = FindRepoFile("models/qwen-talker-0.6b-base-Q8_0.gguf");
        Assert.SkipUnless(modelPath != null, "models/qwen-talker-0.6b-base-Q8_0.gguf not found");

        using var rawModel = GgufModel.Open(modelPath!);
        var table = QwenTtsTalkerPromptBuilder.ReadLanguageTable(rawModel);

        Assert.Equal(10, table.Count);
        Assert.True(table.ContainsKey("english"));
        Assert.True(table.ContainsKey("chinese"));
    }

    /// <summary>The numbers are those of transformers' Qwen2Tokenizer with the files of Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice (2027-01-01).</summary>
    [Theory]
    [InlineData("Let's go, I'm sure it's fine.", new[] { 10061, 594, 728, 11, 358, 2776, 2704, 432, 594, 6915, 13 })]
    [InlineData("He said \"wait\" (twice) - and left at 10,45.", new[] { 1519, 1053, 330, 11489, 1, 320, 15560, 558, 8, 481, 323, 2115, 518, 220, 16, 15, 11, 19, 20, 13 })]
    [InlineData("Don't you think we've done 25 of them?", new[] { 8002, 944, 498, 1744, 582, 3003, 2814, 220, 17, 20, 315, 1105, 30 })]
    public void Tokenizer_CutsTextAsTheMakersDo(string text, int[] expected)
    {
        string? modelPath = FindRepoFile("models/qwen-talker-0.6b-base-Q8_0.gguf");
        Assert.SkipUnless(modelPath != null, "models/qwen-talker-0.6b-base-Q8_0.gguf not found");

        using var rawModel = GgufModel.Open(modelPath!);
        Assert.Equal(expected, QwenTtsTalkerPromptBuilder.Tokenizer(rawModel).Encode(text));
    }

    [Fact]
    public void BuildBasePrompt_WithExplicitLanguage_ProducesOneMoreRowThanAuto()
    {
        string? modelPath = FindRepoFile("models/qwen-talker-0.6b-base-Q8_0.gguf");
        Assert.SkipUnless(modelPath != null, "models/qwen-talker-0.6b-base-Q8_0.gguf not found");

        using var rawModel = GgufModel.Open(modelPath!);
        var weights = QwenTtsTalkerPromptBuilder.Weights.Load(rawModel);
        var tokenizer = QwenTtsTalkerPromptBuilder.Tokenizer(rawModel);
        var languageTable = QwenTtsTalkerPromptBuilder.ReadLanguageTable(rawModel);

        var (autoEmbed, autoRows) = QwenTtsTalkerPromptBuilder.BuildBasePrompt(weights, tokenizer, "Hello there.");
        var (langEmbed, langRows) = QwenTtsTalkerPromptBuilder.BuildBasePrompt(weights, tokenizer, "Hello there.", "english", languageTable);

        // Real layout difference: auto uses a 4-row codec prefix, explicit-language uses 5
        // (adds the real language-id row) -- everything else (role + text body) is identical.
        Assert.Equal(autoRows + 1, langRows);

        foreach (var v in autoEmbed) Assert.False(float.IsNaN(v) || float.IsInfinity(v));
        foreach (var v in langEmbed) Assert.False(float.IsNaN(v) || float.IsInfinity(v));

        Assert.Throws<System.ArgumentException>(() =>
            QwenTtsTalkerPromptBuilder.BuildBasePrompt(weights, tokenizer, "Hello there.", "klingon", languageTable));
    }
}
