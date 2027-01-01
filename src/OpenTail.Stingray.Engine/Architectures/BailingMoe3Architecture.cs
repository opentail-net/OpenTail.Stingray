namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>bailingmoe3</c> (Ling-3.0-tiny, e.g. inclusionAI/Ling-3.0-tiny-GGUF). Admitted 2027-01-01 for text on the processor; ported from llama.cpp
/// <c>src/models/bailingmoe3.cpp</c> (revision 36d818e16). Hybrid: Kimi Delta Attention (KDA)
/// recurrent layers (head_count_kv 0) and MLA attention layers (head_count_kv 1, with a per-head sigmoid output gate). NORM RoPE (not NEOX);
/// sigmoid MoE routing with a selection bias, grouped top-k, and a shared expert; a leading dense block.
/// </summary>
internal static class BailingMoe3Architecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "bailingmoe3",
        // llama.cpp rope table (36d818e16): bailingmoe3 is NORM (consecutive pairs), so UsesNeoxRope stays false.
        // The MLA layers carry an attn_gate (one sigmoid per head, applied before attn_output); the MoE uses expert groups (8, keep 4).
        ApplyModelSemantics = ctx => ctx.Baseline with
        {
            AttentionOutputGate = true,
            AttentionOutputGatePerHead = true,
            GroupLimitedMoeRouting = true,
        },
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "Ling 3.0's Kimi Delta Attention layers are implemented on the CPU pass only (2027-01-01).",
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Ling 3.0 (`bailingmoe3`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
