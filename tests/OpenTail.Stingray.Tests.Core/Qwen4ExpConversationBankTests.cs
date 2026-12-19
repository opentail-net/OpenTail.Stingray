using System.Text;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Several conversations in the single-request engine (qwen4exp): turns of two conversations that alternate resume where each
/// left off, a third starts after the system prompt they share, and every reply equals a cold run's. Greedy, with the MTP
/// decoder. Real trunk and shared MTP head; skipped when absent.
/// </summary>
public sealed class Qwen4ExpConversationBankTests
{
    private static string System() => "<|im_start|>system\nYou are a careful assistant. " + string.Concat(Enumerable.Range(1, 14)
        .Select(i => $"Rule {i}: keep answers short and state only what you know. ")) + "<|im_end|>\n";

    private static string User(string text) => $"<|im_start|>user\n{text}<|im_end|>\n";
    private const string Open = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    [Fact]
    public async Task AlternatingConversations_ResumeWhereTheyLeftOff_AndMatchColdRuns()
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

        string system = System();
        int systemTokens = tok.Encode(system).Count;
        string a1 = system + User("Name the capital of France."), b1 = system + User("What is 12 times 12?");

        // With the bank: A, B, A again, then a new conversation C.
        engine.ConversationCacheBytes = 4L << 30;
        var replyA1 = await Run(engine, a1);
        var replyB1 = await Run(engine, b1);
        string a2 = a1 + Open + replyA1.Text + "<|im_end|>\n" + User("And of Spain?");
        var replyA2 = await Run(engine, a2);
        string b2 = b1 + Open + replyB1.Text + "<|im_end|>\n" + User("And 13 times 13?");
        var replyB2 = await Run(engine, b2);
        Console.WriteLine($"[BANK] system={systemTokens} reused: A1={replyA1.Reused} B1={replyB1.Reused} A2={replyA2.Reused} B2={replyB2.Reused} entries={engine.ConversationCacheEntries}");

        Assert.Equal(0, replyA1.Reused);
        Assert.Equal(systemTokens, replyB1.Reused);   // a first turn starts after the shared system prompt
        Assert.True(replyA2.Reused > tok.Encode(a1).Count, $"A's second turn reused {replyA2.Reused} tokens");
        Assert.True(replyB2.Reused > tok.Encode(b1).Count, $"B's second turn reused {replyB2.Reused} tokens");

        // Without it and from an empty state, every reply is the same.
        engine.ConversationCacheBytes = 0;
        foreach (var (prompt, warm) in new[] { (a1, replyA1), (b1, replyB1), (a2, replyA2), (b2, replyB2) })
        {
            engine.Reset();
            var cold = await Run(engine, prompt);
            Assert.Equal(0, cold.Reused);
            Assert.Equal(cold.Text, warm.Text);
        }
    }

    private static async Task<(string Text, long Reused)> Run(InferenceEngine engine, string history)
    {
        long before = engine.PrefillTokensReused;
        var text = new StringBuilder();
        var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = 24, SpecType = SpecType.Mtp, RepetitionPenalty = 1f, ThinkingDisabled = true };
        await foreach (var chunk in engine.GenerateChunksAsync(history + Open, sp, canonicalHistoryPrefix: history))
            if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
        return (text.ToString(), engine.PrefillTokensReused - before);
    }
}
