namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>smallthinker</c> (SmallThinker 4B-A0.6B, e.g. Tiiny/SmallThinker-4BA0.6B-Instruct-GGUF). <b>NOT admitted</b> (CLAUDE.md rule 14): ported from
/// llama.cpp <c>src/models/smallthinker.cpp</c> (revision 36d818e16). GQA attention with NEOX RoPE on every layer (this GGUF has no sliding-window
/// key, so no layer is SWA or NoPE); a MoE block whose router reads the layer input before the attention norm, with gated-ReLU experts
/// (LLM_FFN_RELU with a gate), top-k normalisation and no shared expert. The short golden is Exact; the 158-token golden has one near-tie
/// (docs/2-coverage/2026-11-28-llama-cpp-port-wave-plan.md, item 18).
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
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-28-llama-cpp-port-wave-plan.md",
        // NOT admitted (CLAUDE.md rule 14): the long-prompt golden reads NearTie at 31 of 32 (wave plan, item 18).
        RefusalReason = "Ported from llama.cpp smallthinker.cpp (36d818e16). The short golden is Exact; the 158-token golden has one near-tie at 31 of 32.",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
