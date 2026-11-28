namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>arcee</c> (Arcee AFM-4.5B, arcee-ai/AFM-4.5B-GGUF). Admitted 2026-11-28 for CPU text generation on the Q8_0 file, on an Exact golden
/// (<c>Goldens/arcee.golden.json</c>, llama.cpp 36d818e16). Ported from llama.cpp <c>src/models/arcee.cpp</c>: the Llama dense transformer
/// (RMS norms, NORM RoPE with YaRN factor 20, GQA) with a non-gated FFN: ffn_up and ffn_down only, ReLU squared (LLM_FFN_RELU_SQR, LLM_FFN_SEQ),
/// the same non-gated ReLU² FFN as jais2 (UsesReluSquared).
/// </summary>
internal static class ArceeArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "arcee",
        ApplyModelSemantics = ctx => ctx.Baseline with { UsesReluSquared = true },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "AFM-4.5B (`arcee`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
