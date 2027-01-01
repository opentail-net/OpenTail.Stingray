namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>refact</c> (Refact-1.6B fill-in-the-middle; maddes8cht/smallcloudai-Refact-1_6B-fim-gguf at revision ee4491d5, Q8_0).
/// Admitted 2027-01-01 for text on the processor. Ported from llama.cpp 36d818e16 <c>src/models/refact.cpp</c>.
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
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "its positions are a bias on the attention scores (ALiBi), which is checked on the processor only",
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Refact (`refact`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
