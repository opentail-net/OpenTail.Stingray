namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>k2-horizon</c> (K2-Horizon; the 1B dense checkpoint of 28 layers from IFM/K2-Horizon-0.9B-GGUF). Admitted 2026-11-28 for CPU text generation
/// on the Q8_0 file, on an Exact golden (<c>Goldens/k2-horizon.golden.json</c>, llama.cpp 36d818e16). Ported from llama.cpp
/// <c>src/models/k2-horizon.cpp</c>. The checkpoint is a plain dense GQA transformer: RMS norms (one group), NEOX RoPE with YaRN (factor 16,
/// original context 8192), SwiGLU FFN. The reference graph's MoE, MoVA, QK-norm and attention-gate parts are not in this checkpoint and are not ported.
/// </summary>
internal static class K2HorizonArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "k2-horizon",
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "K2-Horizon (`k2-horizon`)",
        EvidenceDoc = "docs/STATUS.md",
        // llama.cpp llama_model_rope_type: K2_HORIZON is in the NEOX group (the pairs of head values are offset by n_rot/2).
        UsesNeoxRope = true,
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
