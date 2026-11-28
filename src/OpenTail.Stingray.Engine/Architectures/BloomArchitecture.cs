namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>bloom</c> (BigScience BLOOM; fp16 GGUF of bigscience/bloom-560m, e.g. afrideva/bloom-560m-GGUF at revision fe8ad7e97957).
/// <b>Admitted</b> 2026-11-28 for CPU text generation, verified against llama.cpp 36d818e16 <c>src/models/bloom.cpp</c> (golden exact on both cases).
/// ALiBi attention with a fixed max bias of 8 (the reference hard-codes it; the GGUF has no key for it), no RoPE, LayerNorm with bias,
/// a LayerNorm on the token embedding (<c>token_embd_norm</c>) before layer 0, a non-gated GELU FFN with biases, and a separate output projection.
/// </summary>
internal static class BloomArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "bloom",
        ApplyModelSemantics = ctx => ctx.Baseline with
        {
            AlibiMaxBias = 8f,                                            // bloom.cpp: hparams.f_max_alibi_bias = 8.0f
            NoRopeLayerStep = 1,                                          // bloom.cpp builds no RoPE
            EmbeddingLayerNorm = true,                                    // tok_norm on the embedding before layer 0
        },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "BLOOM (`bloom`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
