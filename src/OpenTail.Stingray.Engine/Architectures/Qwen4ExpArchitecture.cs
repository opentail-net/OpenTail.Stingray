namespace OpenTail.Stingray.Engine;

internal static class Qwen4ExpArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "qwen4exp",
        Status = AdmissionStatus.Admitted,
        EvidenceDoc = "docs/2-coverage/2026-11-08-qwen38-remaining-work-plan.md",
        StatusAnchor = "Qwen 3.8 Flash Next (`qwen4exp`)",
        ForwardPassFamily = ForwardPassFamily.HybridGdn, // Gated-DeltaNet hybrid, like qwen35
        RetainsWholeSequenceStates = true, // about 100 MB per retained prefix (plan 7.5)
        ThinkingLeavesAnswerRoom = true,
        DefaultContextTokens = 32_768, // state grows with use, about 57 KB a token (1.8 GB when full); the longest length measured
        PrefillChunkTokens = Qwen4ExpForwardPass.PrefillChunk, // a long prompt's scratch is one chunk (scout's estimate)
        ImageProjector = ImageProjectorKind.QwenVl, // the loader accepts an mmproj; SupportsImageInput stays false until verified
        // Admitted 2026-11-09 for text generation and tool calls on the UD-IQ1_S checkpoint. Image input, video,
        // MTP speculation and the per-step MTP oracle are not admitted (waivers in the plan's admission entry).
        CreateForwardPass = BuildForwardPass,
    };

    /// <summary>Loads the qwen4exp trunk for the server. Local investigation only until admission (CLAUDE.md rule 14).</summary>
    private static OpenTail.Stingray.Core.IForwardPass BuildForwardPass(ArchitectureLoadContext ctx)
    {
        var model = ctx.Probe.Gguf ?? throw new InvalidOperationException("qwen4exp needs a GGUF model.");
        int totalLayers = (int)Convert.ToInt64(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, totalLayers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, totalLayers);
        var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: ctx.ContextSize);
        ctx.TrackDisposable(pass);
        AttachInFileMtpHead(pass, model, hp, tensors);
        return pass;
    }

    /// <summary>
    /// Files that keep the MTP block after the trunk (bartowski's Qwen4: block_count 41, nextn_predict_layers 1, the head
    /// in blk.40) get the head attached, so <c>--spec-type mtp</c> and SpecType.Mtp can use it. Before 2026-12-11 only
    /// tests attached a head, so MTP was not reachable from the CLI or the server. A separate MTP GGUF is not loaded here.
    /// </summary>
    private static void AttachInFileMtpHead(Qwen4ExpForwardPass pass, OpenTail.Stingray.Core.GgufModel model,
        Qwen4ExpHyperparams hp, Qwen4ExpTensorSet tensors)
    {
        if (hp.NumLayerNextn <= 0 || Environment.GetEnvironmentVariable("STINGRAY_Q4E_MTP") == "0") return;
        int block = hp.NumLayer - hp.NumLayerNextn;
        if (model.FindTensor($"blk.{block}.nextn.eh_proj.weight") is null) return;
        pass.AttachMtpHead(Qwen4ExpMtpHead.Load(model, tensors, blockIndex: block, embedDim: hp.EmbedDim, hc: hp.HyperConnectionCount, hp));
    }
}
