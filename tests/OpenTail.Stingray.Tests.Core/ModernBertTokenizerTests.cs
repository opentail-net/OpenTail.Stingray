using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The modern-bert pre-tokenizer label (step 4): it is the GPT-2 split in llama.cpp 36d818e16 (<c>llama-vocab.cpp</c> 2519). Expected ids are
/// the reference's core ids (without its BOS and EOS) for the gte-reranker-modernbert F16 GGUF, from <c>llama-tokenize --ids</c>, recorded in
/// <c>docs/2-coverage/2026-11-29-modernbert-port-plan.md</c>. Skips loudly when the checkpoint is absent. Point
/// <c>STINGRAY_MODERNBERT_GGUF</c> at the GGUF to run it.
/// </summary>
public sealed class ModernBertTokenizerTests
{
    private static readonly string DefaultGguf = @"H:\_models\embed\gte-reranker-modernbert\gte-reranker-modernbert-base-f16.gguf";

    private static string GgufPath => Environment.GetEnvironmentVariable("STINGRAY_MODERNBERT_GGUF") ?? DefaultGguf;

    [Fact]
    public void ModernBertPreType_IsAKnownGpt2Split()
    {
        Assert.Contains("modern-bert", PreTokenizerPatterns.KnownPreTypes);
        Assert.True(PreTokenizerPatterns.TryResolve("modern-bert", out _));
        Assert.True(PreTokenizerPatterns.TryResolve("gpt-2", out _));
    }

    [Fact]
    public void Query_CoreIds_EqualTheReference()
    {
        Assert.SkipUnless(File.Exists(GgufPath), "modern-bert reranker GGUF not present; set STINGRAY_MODERNBERT_GGUF to run this check");

        using var model = GgufModel.Open(GgufPath);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        Assert.Equal(new[] { 1276, 310, 253, 5347, 273, 6181, 32 }, tokenizer.Encode("What is the capital of France?").ToArray());
    }

    [Fact]
    public void Document_CoreIds_EqualTheReference()
    {
        Assert.SkipUnless(File.Exists(GgufPath), "modern-bert reranker GGUF not present; set STINGRAY_MODERNBERT_GGUF to run this check");

        using var model = GgufModel.Open(GgufPath);
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        Assert.Equal(new[] { 36062, 310, 253, 5347, 285, 6253, 2846, 273, 6181, 15 },
            tokenizer.Encode("Paris is the capital and largest city of France.").ToArray());
        Assert.Equal(new[] { 39419, 24288, 403, 247, 1175, 2603, 273, 23160, 15 },
            tokenizer.Encode("Bananas are a good source of potassium.").ToArray());
    }
}
