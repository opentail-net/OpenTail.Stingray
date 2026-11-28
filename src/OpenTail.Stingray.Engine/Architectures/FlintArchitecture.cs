namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>flint</c> (RecursiveSI/flint, a 40B mixture of experts with about 2.5B active; GGUF from unsloth/flint-GGUF). <b>NOT admitted</b>
/// (CLAUDE.md rule 14): ported from llama.cpp <c>src/models/flint.cpp</c> (revision 36d818e16) and not yet verified against a golden on a
/// real checkpoint. Two dense leading blocks, then MoE with sigmoid routing, normalised top-6 and no selection bias, and a shared expert.
/// Full-attention layers carry no RoPE; the sliding layers (window 513) carry RoPE. Learned per-head attention sinks run on the CPU
/// attention paths only.
/// </summary>
internal static class FlintArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "flint",
        UsesNeoxRope = true,
        ApplyModelSemantics = ApplySemantics,
        // The learned attention sinks (attn_sinks.weight) are applied in the generic CPU attention only; the Vulkan and CUDA attention
        // kernels have no sink term, so a flint layer there would silently drop it.
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "flint's learned attention sinks are implemented on the CPU attention paths only (2026-11-29).",
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-28-flint-port-plan.md",
        RefusalReason = "Ported from llama.cpp flint.cpp (36d818e16), not yet verified against a golden on a real checkpoint.",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };

    private static ModelHyperparams ApplySemantics(ModelArchitectureSemanticsContext ctx)
    {
        var hp = ctx.Baseline;
        int numLayers = hp.NumLayers;
        if (numLayers <= 0) return hp;
        return hp with
        {
            SlidingWindowSize = ctx.Int("attention.sliding_window"),
            IsSwaLayer = SlidingLayers(ctx.BoolArray("attention.sliding_window_pattern"), numLayers),
            // llama.cpp flint.cpp: RoPE is applied exactly where rope_pattern is set (the sliding layers in every flint GGUF checked, the
            // full-attention layers carry no RoPE). The rotary base is the same on both layer types.
            RopeOnlySwaLayers = true,
        };
    }

    /// <summary>Per-layer sliding flags from the GGUF bool array, cycled when shorter; all false when the array is absent.</summary>
    internal static bool[] SlidingLayers(IReadOnlyList<bool>? pattern, int numLayers)
    {
        var swa = new bool[numLayers];
        for (int i = 0; i < numLayers; i++)
            swa[i] = pattern is { Count: > 0 } && pattern[i % pattern.Count];
        return swa;
    }
}
