namespace OpenTail.Stingray.Engine;

internal static class MellumArchitecture
{
    // mellum (JetBrains Mellum2 / Mellum2.1, 12B total, 2.5B active). PORTED, NOT ADMITTED (CLAUDE.md rule 14).
    // Reference: llama.cpp src/models/mellum.cpp at 36d818e16 (checked out at examples/llama.cpp/llama.cpp).
    // A qwen3moe-style block: per-head RMS norm on Q and K, NEOX RoPE, softmax-gated MoE with normalised top-k
    // weights (64 experts, 8 used). Interleaved sliding-window attention: a layer whose sliding_window_pattern entry
    // is true uses the sliding window and plain RoPE at rope.freq_base_swa (llama get_rope_params: no YaRN there);
    // the other layers use the normal RoPE table, YaRN when rope.scaling is set. The MTP (nextn) block is not part
    // of base generation and is not loaded here.
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "mellum",
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-29-porting-inventory.md",
        RefusalReason = "mellum is ported from llama.cpp src/models/mellum.cpp (36d818e16) but has no real-weight parity " +
            "receipt yet; the golden at docs/2-coverage/2026-11-29-porting-inventory.md section F.4 is not yet matched.",
        UsesNeoxRope = true,
        ApplyModelSemantics = ApplyMellum,
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "mellum is ported for the CPU dense pass only; no GPU or batching receipt exists.",
        SupportsContinuousBatching = false,
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };

    private static ModelHyperparams ApplyMellum(ModelArchitectureSemanticsContext ctx)
    {
        var hp = ctx.Baseline;
        int layers = hp.NumLayers;

        // sliding_window_pattern: one bool per layer; true marks a sliding-window layer (llama reads it straight into
        // is_swa_impl). A missing pattern means full attention on every layer.
        var pattern = ctx.BoolArray("attention.sliding_window_pattern");
        var swa = new bool[layers];
        for (int i = 0; i < layers; i++)
            swa[i] = pattern is { Count: > 0 } && i < pattern.Count && pattern[i];

        return hp with
        {
            NormalizeMoeTopKWeights = true,
            IsSwaLayer = swa,
            SlidingWindowSize = ctx.Int("attention.sliding_window"),
            RopeThetaSwa = ctx.Float("rope.freq_base_swa", hp.RopeTheta),
            RopeOnlySwaLayers = false,
        };
    }
}
