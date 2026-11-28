namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>falcon-h1</c> (Falcon-H1 family, e.g. tiiuae/Falcon-H1-0.5B-Instruct-GGUF). Admitted 2026-11-28 for CPU text generation on the 0.5B
/// Q8_0 checkpoint, on a NearTie golden (<c>Goldens/falcon-h1.golden.json</c>, llama-server 10306) and a BF16 teacher-forced check; the
/// evidence is in docs/STATUS.md and the port plan. Ported from llama.cpp <c>src/models/falcon-h1.cpp</c> (revision 36d818e16). Every layer
/// runs attention and a Mamba-2 mixer on the same normed input and adds the two outputs before the residual (see
/// <see cref="OpenTail.Stingray.Core.ModelGraph.Mamba2ParallelWithAttention"/>). Unlike granitehybrid, no layer replaces attention.
/// </summary>
internal static class FalconH1Architecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "falcon-h1",
        Traits = new() { Hybrid = OpenTail.Stingray.Core.HybridKind.Mamba2Parallel },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Falcon-H1 (`falcon-h1`)",
        EvidenceDoc = "docs/STATUS.md",
        // llama.cpp llama_model_rope_type: FALCON_H1 pairs head values offset by n_rot/2 (NEOX).
        UsesNeoxRope = true,
        SupportsContinuousBatching = false,
        ForwardPassFamily = ForwardPassFamily.HybridGdn,
        CreateForwardPass = CommonForwardPassFactory.CreateHybridGdn,
    };
}
