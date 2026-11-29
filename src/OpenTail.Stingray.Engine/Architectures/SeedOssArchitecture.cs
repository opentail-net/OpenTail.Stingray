namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>seed_oss</c> (Seed-OSS-36B-Instruct, e.g. unsloth/Seed-OSS-36B-Instruct-GGUF). <b>NOT admitted</b> (CLAUDE.md rule 14): ported
/// from llama.cpp <c>src/models/seed-oss.cpp</c> (revision 36d818e16) and not yet verified against a golden on a real checkpoint. A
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
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-30-seed-oss-port-plan.md",
        // Ported, not verified (CLAUDE.md rule 14). Admission needs a llama.cpp 36d818e16 golden on the same checkpoint.
        RefusalReason = "Ported from llama.cpp seed-oss.cpp (36d818e16), not yet verified against a golden on a real checkpoint.",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
