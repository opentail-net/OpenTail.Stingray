namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>bitnet</c> (BitNet b1.58 large, GGUF F16, llama.cpp 36d818e16 <c>src/models/bitnet.cpp</c>). Admitted 2026-11-29 for CPU text
/// generation on <c>mradermacher/bitnet_b1_58-large-GGUF</c> (F16, revision 24e25d406a8c), on an Exact golden (<c>Goldens/bitnet.golden.json</c>,
/// llama.cpp 36d818e16, CPU build). A standalone CPU forward pass (<see cref="BitNetForwardPass"/>): the attention sub-norm and the FFN sub-norm
/// sit inside the sub-layers, which the shared dense path cannot express. Plan: docs/2-coverage/2026-11-29-bitnet-port-plan.md.
/// </summary>
internal static class BitNetArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "bitnet",
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "BitNet b1.58 (`bitnet`)",
        EvidenceDoc = "docs/STATUS.md",
        // NEOX (rotate-half) RoPE: llama-model.cpp llama_model_rope_type returns LLAMA_ROPE_TYPE_NEOX for BITNET (line 4039, 36d818e16).
        UsesNeoxRope = true,
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "CPU only: the attention and FFN sub-norms exist only in the standalone CPU pass.",
        CreateForwardPass = BitNetForwardPass.Create,
        // The golden verifier runs this same class (not the dense pass), so admit-arch --golden tests the code the CLI runs.
        CreateGoldenPass = (model, maxContext) => new BitNetForwardPass(model, maxContext),
    };
}
