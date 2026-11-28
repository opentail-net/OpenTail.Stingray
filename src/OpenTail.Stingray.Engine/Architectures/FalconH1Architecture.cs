namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>falcon-h1</c> (Falcon-H1 family, e.g. tiiuae/Falcon-H1-0.5B-Instruct-GGUF). <b>NOT admitted</b> (CLAUDE.md rule 14): ported from
/// llama.cpp <c>src/models/falcon-h1.cpp</c> (revision 36d818e16) and not yet verified against a golden. Every layer runs attention and a
/// Mamba-2 mixer on the same normed input and adds the two outputs before the residual (see
/// <see cref="OpenTail.Stingray.Core.ModelGraph.Mamba2ParallelWithAttention"/>). Unlike granitehybrid, no layer replaces attention.
/// </summary>
internal static class FalconH1Architecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "falcon-h1",
        Traits = new() { Hybrid = OpenTail.Stingray.Core.HybridKind.Mamba2Parallel },
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-28-llama-cpp-port-wave-plan.md",
        // Ported, not verified (CLAUDE.md rule 14). Admission needs a golden from llama.cpp b10306 (or a newer build) on the same checkpoint.
        RefusalReason = "Ported from llama.cpp falcon-h1.cpp (36d818e16), not yet verified against a golden on a real checkpoint.",
        // llama.cpp llama_model_rope_type: FALCON_H1 pairs head values offset by n_rot/2 (NEOX).
        UsesNeoxRope = true,
        SupportsContinuousBatching = false,
        ForwardPassFamily = ForwardPassFamily.HybridGdn,
        CreateForwardPass = CommonForwardPassFactory.CreateHybridGdn,
    };
}
