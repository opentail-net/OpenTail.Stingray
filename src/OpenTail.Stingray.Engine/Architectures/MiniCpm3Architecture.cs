namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>minicpm3</c> (MiniCPM3-4B, e.g. openbmb/MiniCPM3-4B-GGUF). <b>NOT admitted</b> (CLAUDE.md rule 14): ported from llama.cpp
/// <c>src/models/minicpm3.cpp</c> (revision 36d818e16) and not yet verified against a golden on a real checkpoint. Multi-head latent attention
/// (the DeepSeek-2 MLA path: q_lora and kv_lora ranks, a shared RoPE key on the trailing dims), the MiniCPM scales (embeddings x12, residual branches
/// x 1.4/sqrt(n_layer), logits x 256/n_embd, the same as the admitted <c>minicpm</c> family), NEOX RoPE, and LongRoPE factor tensors.
/// </summary>
internal static class MiniCpm3Architecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "minicpm3",
        // llama.cpp llama-model.cpp rope table (36d818e16): LLM_ARCH_MINICPM3 is in the NEOX group (return at line 4039).
        UsesNeoxRope = true,
        // minicpm3.cpp hard-codes embd x12, residual x 1.4/sqrt(n_layer) and lm-head x 256/n_embd; the Granite MiniCPM branch computes the same.
        ApplyModelSemantics = ctx => FamilyModelSemantics.Granite(ctx, miniCpm: true),
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-28-llama-cpp-port-wave-plan.md",
        // Ported, not verified (CLAUDE.md rule 14). Admission needs a llama.cpp 36d818e16 golden on the same checkpoint.
        RefusalReason = "Ported from llama.cpp minicpm3.cpp (36d818e16), not yet verified against a golden on a real checkpoint.",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
