namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>mpt</c> (MosaicML MPT; e.g. QuantFactory/mpt-7b-GGUF at revision 589ff8bab542, Q8_0). <b>Admitted</b> 2026-11-28 for CPU text generation on the Q8_0 checkpoint (golden exact on both cases). Ported from llama.cpp
/// 36d818e16 <c>src/models/mpt.cpp</c>. ALiBi (<c>mpt.attention.max_alibi_bias</c>,
/// read from the GGUF), no RoPE, LayerNorm without a bias (weight-only norms, so the descriptor sets <c>UsesLayerNorm</c>), no projection
/// biases, a non-gated tanh-GELU FFN, and an output tied to the token embedding. The QKV clamp (<c>attention.clamp_kqv</c>) is not implemented:
/// a file that sets it is refused.
/// </summary>
internal static class MptArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "mpt",
        ApplyModelSemantics = ctx =>
        {
            // The QKV clamp (attention.clamp_kqv, llama.cpp build_qkv) is not implemented: refuse a file that sets it rather than decode differently.
            if (ctx.Baseline.AttentionClampKqv > 0f)
                throw new NotSupportedException($"attention.clamp_kqv = {ctx.Baseline.AttentionClampKqv}: the MPT QKV clamp (llama.cpp mpt.cpp build_qkv) is not implemented in this engine yet.");
            return ctx.Baseline with
            {
                UsesLayerNorm = true,   // mpt.cpp build_norm(LLM_NORM) with weight-only norms (no bias tensors in this checkpoint)
                NoRopeLayerStep = 1,    // mpt.cpp builds no RoPE; positions come from ALiBi
            };
        },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "MPT (`mpt`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
