namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>bailingmoe2</c> (Ling/Ring 2.0 mini, e.g. inclusionAI/Ring-mini-2.0-GGUF). Admitted 2027-01-01 for text on the processor.
/// Ported from llama.cpp <c>src/models/bailingmoe2.cpp</c> (revision 36d818e16). A Qwen3-style block (fused QKV,
/// per-head QK RMS norms, NEOX RoPE) with a leading dense block, then MoE layers: sigmoid routing with a selection bias (exp_probs_b, chosen on the
/// biased scores, weights taken unbiased), and a shared expert added to the routed sum.
/// </summary>
internal static class BailingMoe2Architecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "bailingmoe2",
        // llama.cpp llama-model.cpp rope table (36d818e16): LLM_ARCH_BAILINGMOE2 is in the NEOX group.
        UsesNeoxRope = true,
        // llama.cpp applies DeepSeek-V3 style group-limited top-k when expert_group_count > 1 (this checkpoint: 8 groups, 4 kept).
        ApplyModelSemantics = ctx => ctx.Baseline with { GroupLimitedMoeRouting = true },
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "its experts are chosen in groups, which only the processor does",
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Ring 2.0 (`bailingmoe2`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
