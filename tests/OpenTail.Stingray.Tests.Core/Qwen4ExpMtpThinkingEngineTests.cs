using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// MTP with a reasoning phase (2026-12-19): on qwen4exp the engine's MTP path routes thinking to Thinking chunks as the plain
/// loop does. Greedy MTP is lossless, so for a prompt that opens a thinking block, plain and MTP decoding must give the same
/// Thinking text and the same Text. Real trunk and shared MTP head; skipped when absent.
/// </summary>
public sealed class Qwen4ExpMtpThinkingEngineTests
{
    private const string Prompt =
        "<|im_start|>user\nWhat is 17 times 23? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n";

    [Fact]
    public async Task GreedyMtp_WithThinking_RoutesLikePlainDecode()
    {
        string? trunkPath = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(trunkPath is not null, Qwen4ExpTestSupport.RequiredMessage);

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(trunk, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(trunk);
        var (thinkId, endThinkId) = tok.ReasoningTokens;
        Assert.True(thinkId >= 0 && endThinkId >= 0, "the tokenizer has no reasoning tokens");

        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var plain = await Collect(engine, new SamplingParams { Temperature = 0f, MaxNewTokens = 48, SpecType = SpecType.None, RepetitionPenalty = 1f });
        var withMtp = await Collect(engine, new SamplingParams { Temperature = 0f, MaxNewTokens = 48, SpecType = SpecType.Mtp, RepetitionPenalty = 1f });

        Console.WriteLine($"PLAIN thinking=[{plain.Thinking}] text=[{plain.Text}]");
        Console.WriteLine($"MTP   thinking=[{withMtp.Thinking}] text=[{withMtp.Text}]");
        Assert.False(string.IsNullOrEmpty(plain.Thinking), "the prompt should start inside a thinking block");
        Assert.Equal(plain.Thinking, withMtp.Thinking);
        Assert.Equal(plain.Text, withMtp.Text);
    }

    /// <summary>
    /// With a thinking budget the MTP path stops at the budget and feeds the close marker itself, as the plain loop forces
    /// it: greedy, the Thinking and Text match plain decoding. Several budgets, so the phase ends both after a whole draft block and
    /// on a single plain step (whose token the model had not been given before the close, until 2026-12-22).
    /// </summary>
    [Fact]
    public async Task GreedyMtp_WithThinkingBudget_ClosesWhereThePlainLoopDoes()
    {
        string? trunkPath = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        Assert.SkipUnless(trunkPath is not null, Qwen4ExpTestSupport.RequiredMessage);

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(trunk, tensors, pass.NumLayers, hp.EmbedDim, hp.HyperConnectionCount, hp));
        var tok = GgufTokenizer.FromGgufModel(trunk);
        var (thinkId, endThinkId) = tok.ReasoningTokens;

        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        foreach (int budget in new[] { 1, 2, 9, 10, 11 })
        {
            var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = 40, MaxThinkingTokens = budget, RepetitionPenalty = 1f };
            var plain = await Collect(engine, sp with { SpecType = SpecType.None });
            var withMtp = await Collect(engine, sp with { SpecType = SpecType.Mtp });

            Console.WriteLine($"PLAIN {budget} thinking=[{plain.Thinking}] text=[{plain.Text}]");
            Console.WriteLine($"MTP   {budget} thinking=[{withMtp.Thinking}] text=[{withMtp.Text}]");
            Assert.False(string.IsNullOrEmpty(plain.Text), "the budget should force an answer after the thinking block");
            Assert.Equal(plain.Thinking, withMtp.Thinking);
            Assert.Equal(plain.Text, withMtp.Text);
        }
    }

    private static async Task<(string Thinking, string Text)> Collect(InferenceEngine engine, SamplingParams sp)
    {
        var thinking = new StringBuilder();
        var text = new StringBuilder();
        await foreach (var chunk in engine.GenerateChunksAsync(Prompt, sp))
        {
            if (chunk.Kind == GenerateChunkKind.Thinking) thinking.Append(chunk.Text);
            else if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
        }
        return (thinking.ToString(), text.ToString());
    }
}
