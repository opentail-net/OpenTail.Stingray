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
        string? mtpPath = ModelLocator.FindDeep("mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf");
        Assert.SkipUnless(trunkPath is not null, "Qwen3.8-Flash-Next UD-IQ1_S checkpoint is required (paged, 72.5 GB).");
        Assert.SkipUnless(mtpPath is not null, "Qwen3.8 MTP shared Q4_K_M head is required (1.9 GB).");

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        using var mtp = GgufModel.Open(mtpPath!);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(mtp, tensors, blockIndex: totalLayers, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount));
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
    /// it: greedy, the Thinking and Text match plain decoding (budget 10, so the close is forced mid-thought).
    /// </summary>
    [Fact]
    public async Task GreedyMtp_WithThinkingBudget_ClosesWhereThePlainLoopDoes()
    {
        string? trunkPath = ModelLocator.FindDeep(Qwen4ExpTestSupport.TrunkFileName);
        string? mtpPath = ModelLocator.FindDeep("mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf");
        Assert.SkipUnless(trunkPath is not null, "Qwen3.8-Flash-Next UD-IQ1_S checkpoint is required (paged, 72.5 GB).");
        Assert.SkipUnless(mtpPath is not null, "Qwen3.8 MTP shared Q4_K_M head is required (1.9 GB).");

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        using var mtp = GgufModel.Open(mtpPath!);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(mtp, tensors, blockIndex: totalLayers, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount));
        var tok = GgufTokenizer.FromGgufModel(trunk);
        var (thinkId, endThinkId) = tok.ReasoningTokens;

        using var engine = new InferenceEngine(pass, tok, "qwen4exp", thinkId, endThinkId);
        var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = 40, MaxThinkingTokens = 10, RepetitionPenalty = 1f };
        var plain = await Collect(engine, sp with { SpecType = SpecType.None });
        var withMtp = await Collect(engine, sp with { SpecType = SpecType.Mtp });

        Console.WriteLine($"PLAIN thinking=[{plain.Thinking}] text=[{plain.Text}]");
        Console.WriteLine($"MTP   thinking=[{withMtp.Thinking}] text=[{withMtp.Text}]");
        Assert.False(string.IsNullOrEmpty(plain.Text), "the budget should force an answer after the thinking block");
        Assert.Equal(plain.Thinking, withMtp.Thinking);
        Assert.Equal(plain.Text, withMtp.Text);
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
