namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>refact</c> (Refact-1.6B fill-in-the-middle; maddes8cht/smallcloudai-Refact-1_6B-fim-gguf at revision ee4491d5, Q8_0).
/// <b>NOT admitted</b> (CLAUDE.md rule 14): ported from llama.cpp 36d818e16 <c>src/models/refact.cpp</c>, not yet verified against a golden.
/// RMSNorm, multi-query attention (one KV head), ALiBi with a fixed max bias of 8 (the reference hard-codes it; the GGUF has no key for it),
/// no RoPE, no projection biases, a SiLU-gated FFN, and a separate output projection.
/// </summary>
internal static class RefactArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "refact",
        ApplyModelSemantics = ctx => ctx.Baseline with
        {
            AlibiMaxBias = 8f,      // refact.cpp: hparams.f_max_alibi_bias = 8.0f (a constant of the reference, not a GGUF key)
            NoRopeLayerStep = 1,    // refact.cpp builds no RoPE
        },
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-28-refact-port-plan.md",
        // Ported, not verified (CLAUDE.md rule 14). Admission needs a llama.cpp 36d818e16 golden on the same checkpoint.
        RefusalReason = "Ported from llama.cpp refact.cpp (36d818e16) (ALiBi, multi-query attention); not yet verified against a golden on a real checkpoint.",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
