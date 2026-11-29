namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>seed_oss</c> (Seed-OSS-36B-Instruct, e.g. unsloth/Seed-OSS-36B-Instruct-GGUF). <b>Admitted</b> 2026-11-29 for CPU text generation (rule 14 evidence in docs/STATUS.md): ported
/// from llama.cpp <c>src/models/seed-oss.cpp</c> (revision 36d818e16) and verified against a three-case llama.cpp 36d818e16 golden on the IQ4_XS checkpoint. A
/// llama-style block with biased QKV projections, NEOX RoPE (the llama-model.cpp rope switch puts <c>LLM_ARCH_SEED_OSS</c> in the NEOX
/// group), and the post-attention norm (<c>post_attention_norm</c>) applied as the FFN pre-norm, as glm4moe does. Plan:
/// docs/2-coverage/2026-11-30-seed-oss-port-plan.md.
/// </summary>
internal static class SeedOssArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "seed_oss",
        UsesNeoxRope = true,
        // seed-oss.cpp feeds attn_post_norm into the FFN block (the llama ffn_norm slot), not a post-attention-output norm.
        ApplyModelSemantics = ctx => ctx.Baseline with { PostAttnNormIsFfnNorm = true, HasPostAttnNorm = false },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Seed-OSS-36B (`seed_oss`)",
        // Admitted on the three-case golden (NearTie). The decode perf pass stays open (CLAUDE.md rule 7); see docs/STATUS.md.
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
