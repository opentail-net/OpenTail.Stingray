namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>bitnet</c> (BitNet b1.58, llama.cpp 36d818e16 <c>src/models/bitnet.cpp</c>). Written 2026-11-29 as a standalone CPU forward pass
/// (<see cref="BitNetForwardPass"/>), because the attention sub-norm and the FFN sub-norm sit inside the sub-layers and the shared dense
/// path cannot express them. NotAdmitted until the golden is Exact on both cases (CLAUDE.md rule 14). Plan:
/// docs/2-coverage/2026-11-29-bitnet-port-plan.md.
/// </summary>
internal static class BitNetArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "bitnet",
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-29-bitnet-port-plan.md",
        RefusalReason = "Standalone CPU pass written 2026-11-29 from llama.cpp 36d818e16 src/models/bitnet.cpp; the golden against " +
                        "llama-server is not run yet, so the family stays refused (CLAUDE.md rule 14).",
        // NEOX (rotate-half) RoPE: llama-model.cpp llama_model_rope_type returns LLAMA_ROPE_TYPE_NEOX for BITNET (line 4039, 36d818e16).
        UsesNeoxRope = true,
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "CPU only: the attention and FFN sub-norms exist only in the standalone CPU pass.",
        CreateForwardPass = BitNetForwardPass.Create,
        // The golden verifier runs this same class (not the dense pass), so admit-arch --golden tests the code the CLI runs.
        CreateGoldenPass = (model, maxContext) => new BitNetForwardPass(model, maxContext),
    };
}
