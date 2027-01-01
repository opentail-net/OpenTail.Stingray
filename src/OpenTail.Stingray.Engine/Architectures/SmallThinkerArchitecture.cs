namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>smallthinker</c> (SmallThinker 4B-A0.6B, e.g. Tiiny/SmallThinker-4BA0.6B-Instruct-GGUF). Admitted 2027-01-01 for text on the
/// processor; ported from llama.cpp <c>src/models/smallthinker.cpp</c> (revision 36d818e16). GQA attention with NEOX RoPE on every layer (this GGUF has no sliding-window
/// key, so no layer is SWA or NoPE); a MoE block whose router reads the layer input before the attention norm, with gated-ReLU experts
/// (LLM_FFN_RELU with a gate), top-k normalisation and no shared expert.
/// </summary>
internal static class SmallThinkerArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "smallthinker",
        // llama.cpp llama-model.cpp rope table (36d818e16): LLM_ARCH_SMALLTHINKER -> LLAMA_ROPE_TYPE_NEOX.
        UsesNeoxRope = true,
        Traits = new() { NormalizeMoeTopKWeightsByDefault = true },
        // Gated-ReLU experts, and the router on the layer input (smallthinker.cpp: probs = ffn_gate_inp · inpL).
        ApplyModelSemantics = ctx => ctx.Baseline with { ExpertGatedRelu = true, MoeRouterFromLayerInput = true },
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "SmallThinker's gated-ReLU experts and its router on the layer input are implemented on the CPU pass only (2027-01-01).",
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "SmallThinker (`smallthinker`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
