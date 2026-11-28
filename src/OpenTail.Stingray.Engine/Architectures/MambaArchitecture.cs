namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>mamba</c> (pure Mamba-1 language model; Felladrin/gguf-mamba-130m-hf at revision 83ef2222, F16). <b>Admitted</b> 2026-11-28 for CPU text generation (F16 checkpoint; golden exact on both cases). Ported from llama.cpp 36d818e16
/// <c>src/models/mamba.cpp</c> and <c>mamba-base.cpp</c>. Every block is a
/// Mamba-1 mixer with an RMSNorm before it and no attention and no FFN; the dt, B and C norms are optional (applied when present).
/// </summary>
internal static class MambaArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "mamba",
        Traits = new() { Hybrid = OpenTail.Stingray.Core.HybridKind.Mamba1 },
        ApplyModelSemantics = ctx => ctx.Baseline with
        {
            // mamba.cpp builds no FFN in any block: every layer skips it (the loader does not read the FFN tensors either).
            HybridNoFfnLayer = System.Linq.Enumerable.Repeat(true, ctx.Baseline.NumLayers).ToArray(),
            NoRopeLayerStep = 1,    // no attention, so no RoPE; the flag keeps the attention path inert
            // The GGUF has head_count 0 (pure SSM). Attention is never run, but the sizing divides by the head counts
            // (ForwardPass.Attention.cs: numHeads / numKvHeads), so one head each keeps it finite.
            NumHeads = 1,
            NumKvHeads = 1,
        },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Mamba (`mamba`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
