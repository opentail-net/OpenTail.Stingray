using System.Linq;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Phase 4 forward: one MTP draft step on the real trunk and head. Checks shape, finiteness and determinism; the per-step
/// comparison with the reference is a separate check (programme plan, Phase 4). Real checkpoint and head; skipped when absent.
/// </summary>
public sealed class Qwen4ExpMtpForwardTests
{
    private static readonly int[] Prompt = { 760, 6511, 314, 9338, 369 }; // "The capital of France is"

    private static string? FindTrunk() => OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(
        Qwen4ExpTestSupport.TrunkFileName);

    private static string? FindMtp() => OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(
        "mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf");

    [Fact]
    public void DraftStep_IsFiniteAndDeterministic()
    {
        string? trunkPath = FindTrunk();
        string? mtpPath = FindMtp();
        Assert.SkipUnless(trunkPath is not null, "Qwen3.8-Flash-Next UD-IQ1_S checkpoint is required (paged, 72.5 GB).");
        Assert.SkipUnless(mtpPath is not null, "Qwen3.8 MTP shared Q4_K_M head is required (1.9 GB).");

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        using var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);

        using var mtp = GgufModel.Open(mtpPath!);
        var head = Qwen4ExpMtpHead.Load(mtp, tensors, blockIndex: totalLayers, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount);
        pass.AttachMtpHead(head);

        var state = pass.CreateSequenceState();
        ReadOnlySpan<float> trunkLogits = default;
        for (int pos = 0; pos < Prompt.Length; pos++) trunkLogits = pass.Forward(Prompt[pos], pos, state);
        int draft = 0;
        for (int i = 1; i < trunkLogits.Length; i++) if (trunkLogits[i] > trunkLogits[draft]) draft = i;

        var hNext = pass.LastHcResidual.ToArray();
        int hcDim = hp.HyperConnectionCount * hp.EmbedDim;
        Assert.Equal(hcDim, hNext.Length);

        var hOut = new float[hcDim];
        var logits1 = pass.ForwardMtp(draft, hNext, Prompt.Length, state, hOut).ToArray();
        Assert.Equal(trunk_vocab(tensors), logits1.Length);

        // Hand-off to the reference driver: the same residual, token and position, and Stingray's logits.
        string? dumpDir = Environment.GetEnvironmentVariable("QWEN_MTP_DUMP_DIR");
        if (dumpDir is not null && Directory.Exists(dumpDir))
        {
            var bytes = new byte[hNext.Length * 4];
            Buffer.BlockCopy(hNext, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(dumpDir, "mtp_h_in.bin"), bytes);
            File.WriteAllText(Path.Combine(dumpDir, "mtp_meta.txt"), $"{draft} {Prompt.Length} {hNext.Length} {logits1.Length}");
            var lb = new byte[logits1.Length * 4];
            Buffer.BlockCopy(logits1, 0, lb, 0, lb.Length);
            File.WriteAllBytes(Path.Combine(dumpDir, "mtp_logits_stingray.bin"), lb);
            var hb = new byte[hOut.Length * 4];
            Buffer.BlockCopy(hOut, 0, hb, 0, hb.Length);
            File.WriteAllBytes(Path.Combine(dumpDir, "mtp_hout_stingray.bin"), hb);
        }
        Assert.All(logits1, v => Assert.True(float.IsFinite(v)));
        Assert.All(hOut, v => Assert.True(float.IsFinite(v)));

        // The head's own cache advanced, so a repeat at the same position is not required to match; determinism is
        // checked on a fresh sequence instead.
        var fresh = pass.CreateSequenceState();
        for (int pos = 0; pos < Prompt.Length; pos++) pass.Forward(Prompt[pos], pos, fresh);
        var h2 = new float[hcDim];
        var logits2 = pass.ForwardMtp(draft, pass.LastHcResidual, Prompt.Length, fresh, h2).ToArray();
        Assert.Equal(logits1, logits2);
        Assert.Equal(hOut, h2);
    }

    /// <summary>
    /// The cache-only step (prompt replay and the post-verify refresh) must leave the head's cache exactly as the full
    /// step does: a following draft step gives the same logits and hidden either way.
    /// </summary>
    [Fact]
    public void CacheOnlyStep_LeavesTheSameHeadCacheAsTheFullStep()
    {
        string? trunkPath = FindTrunk();
        string? mtpPath = FindMtp();
        Assert.SkipUnless(trunkPath is not null, "Qwen3.8-Flash-Next UD-IQ1_S checkpoint is required (paged, 72.5 GB).");
        Assert.SkipUnless(mtpPath is not null, "Qwen3.8 MTP shared Q4_K_M head is required (1.9 GB).");

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        using var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        using var mtp = GgufModel.Open(mtpPath!);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(mtp, tensors, blockIndex: totalLayers, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount));
        int hcDim = hp.HyperConnectionCount * hp.EmbedDim;

        (float[] Logits, float[] Hidden) Run(bool cacheOnly)
        {
            var state = pass.CreateSequenceState();
            var hidden = new float[Prompt.Length][];
            ReadOnlySpan<float> lg = default;
            for (int pos = 0; pos < Prompt.Length; pos++)
            {
                lg = pass.Forward(Prompt[pos], pos, state);
                hidden[pos] = pass.LastHcResidual.ToArray();
            }
            int draft = 0;
            for (int i = 1; i < lg.Length; i++) if (lg[i] > lg[draft]) draft = i;
            var scratch = new float[hcDim];
            for (int p = 0; p < Prompt.Length; p++)
            {
                ReadOnlySpan<float> prev = p == 0 ? new float[hcDim] : hidden[p - 1];
                if (cacheOnly) pass.AdvanceMtpCache(Prompt[p], prev, p, state);
                else _ = pass.ForwardMtp(Prompt[p], prev, p, state, scratch);
            }
            var hOut = new float[hcDim];
            var logits = pass.ForwardMtp(draft, hidden[^1], Prompt.Length, state, hOut).ToArray();
            return (logits, hOut);
        }

        var full = Run(cacheOnly: false);
        var cacheOnly = Run(cacheOnly: true);
        Assert.Equal(full.Logits, cacheOnly.Logits);
        Assert.Equal(full.Hidden, cacheOnly.Hidden);
    }

    /// <summary>
    /// The chunked prompt replay (PrefillMtp: eh_proj, HC mix and QSA projections as multi-token matvecs) leaves the head's
    /// cache exactly as one cache-only step per token: a following draft step gives the same logits and hidden.
    /// </summary>
    [Fact]
    public void ChunkedPromptReplay_LeavesTheSameHeadCacheAsPerTokenSteps()
    {
        string? trunkPath = FindTrunk();
        string? mtpPath = FindMtp();
        Assert.SkipUnless(trunkPath is not null, "Qwen3.8-Flash-Next UD-IQ1_S checkpoint is required (paged, 72.5 GB).");
        Assert.SkipUnless(mtpPath is not null, "Qwen3.8 MTP shared Q4_K_M head is required (1.9 GB).");

        using var trunk = GgufModel.Open(trunkPath!);
        int totalLayers = (int)Convert.ToInt64(trunk.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(trunk.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(trunk, hp, totalLayers);
        using var pass = new Qwen4ExpForwardPass(trunk, hp, tensors);
        using var mtp = GgufModel.Open(mtpPath!);
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(mtp, tensors, blockIndex: totalLayers, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount));

        // 37 tokens: several indexer pools, an odd count, ids below the draft-vocabulary limit.
        var rng = new Random(5);
        int[] prompt = Enumerable.Range(0, 37).Select(_ => rng.Next(100, 20000)).ToArray();

        (float[] Logits, float[] Hidden) Run(bool chunked)
        {
            pass.ResetCache();
            ReadOnlySpan<float> lg = default;
            for (int pos = 0; pos < prompt.Length; pos++) lg = pass.Forward(prompt[pos], pos);
            int draft = 0;
            for (int v = 1; v < lg.Length; v++) if (lg[v] > lg[draft]) draft = v;
            float[] lastHidden = pass.LastHidden.ToArray();
            if (chunked) pass.PrefillMtp(prompt, 0);
            else
                for (int p = 0; p < prompt.Length; p++)
                    pass.MtpAdvanceCache(prompt[p], p, p == 0 ? new float[lastHidden.Length] : pass.HiddenAt(p - 1).ToArray());
            float[] logits = pass.MtpForward(draft, prompt.Length, lastHidden).ToArray();
            return (logits, pass.MtpLastHidden.ToArray());
        }

        var perToken = Run(chunked: false);
        var chunked = Run(chunked: true);
        Assert.Equal(perToken.Logits, chunked.Logits);
        Assert.Equal(perToken.Hidden, chunked.Hidden);
    }

    private static int trunk_vocab(Qwen4ExpTensorSet tensors) => (int)tensors.Output.Info.Dimensions[1];
}
