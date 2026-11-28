namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>jamba</c> (AI21 Jamba Reasoning 3B, ai21labs/AI21-Jamba-Reasoning-3B-GGUF, F16). Admitted on that checkpoint against llama.cpp
/// 36d818e16 (<c>src/models/jamba.cpp</c>, <c>mamba-base.cpp</c>): Mamba-1 recurrent layers (head_count_kv 0; per-channel decay, dt/B/C RMS
/// norms) interleaved with attention layers that use no RoPE. The FFN is dense: no block has a router, so the <c>expert_count</c> key is ignored.
/// </summary>
internal static class JambaArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "jamba",
        Traits = new() { Hybrid = OpenTail.Stingray.Core.HybridKind.Mamba1 },
        // jamba.cpp: "No RoPE :)" on every attention layer. NoRopeLayerStep 1 makes (layer + 1) % 1 == 0 on every layer, so none rotates.
        // expert_count is 1 and no block has a router (ffn_gate_inp): the FFN is dense, so IsMoE is off despite the key.
        ApplyModelSemantics = ctx => ctx.Baseline with { NoRopeLayerStep = 1, IsMoE = false },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "Jamba (`jamba`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
