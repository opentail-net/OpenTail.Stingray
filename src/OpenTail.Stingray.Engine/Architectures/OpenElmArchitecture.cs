namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>openelm</c> (Apple OpenELM-270M; mradermacher/OpenELM-270M-GGUF at revision a7c55ba8, Q8_0). <b>Admitted</b> 2026-11-28 for CPU text generation,
/// verified against llama.cpp 36d818e16 <c>src/models/openelm.cpp</c> (golden exact on both cases). Layerwise scaling: the query head count (12, 16, 20),
/// the KV head count (3, 4, 5) and the feed-forward width (768 to 5120) are per layer, as the GGUF's arrays say. RMSNorm, QK RMSNorm, NeoX RoPE (the
/// reference's NEOX group), a SiLU-gated FFN, and a tied output.
/// </summary>
internal static class OpenElmArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "openelm",
        UsesNeoxRope = true,
        ApplyModelSemantics = ctx =>
        {
            var hp = ctx.Baseline;
            // Per-layer query heads (array form): NumHeads is their maximum, which sizes the scratch buffers (as Laguna does).
            var heads = ctx.IntArray("attention.head_count");
            // Per-layer KV heads (array form): NumKvHeads is their maximum (the cache's row width); LayerKvHeads carries each layer's
            // count for the fused QKV split, the K/V writes and attention. ModelGraph sets neither array for this family.
            var kvHeads = ctx.IntArray("attention.head_count_kv");
            bool perLayerKv = kvHeads is { Count: > 0 };
            // Per-layer feed-forward widths (768 to 5120): IntermediateDim is their maximum (the buffer size); each layer runs its own width.
            var ffn = ctx.IntArray("feed_forward_length");
            bool perLayerFfn = ffn is { Count: > 1 };
            return hp with
            {
                NumHeads = heads is { Count: > 0 } ? heads.Max() : hp.NumHeads,
                LayerNumHeads = heads is { Count: > 0 } ? heads : null,
                NumKvHeads = perLayerKv ? kvHeads!.Max() : hp.NumKvHeads,
                LayerKvHeads = perLayerKv ? kvHeads : null,
                IntermediateDim = perLayerFfn ? ffn!.Max() : hp.IntermediateDim,
                LayerIntermediateDim = perLayerFfn ? ffn : null,
            };
        },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "OpenELM (`openelm`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
