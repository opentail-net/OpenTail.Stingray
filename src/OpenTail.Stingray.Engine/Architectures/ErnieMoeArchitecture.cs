namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>ernie4_5-moe</c> (ERNIE 4.5 21B-A3B, e.g. unsloth/ERNIE-4.5-21B-A3B-PT-GGUF). Admitted 2026-11-28 for CPU text generation on the Q5_K_M file, on an
/// Exact golden (<c>Goldens/ernie4_5-moe.golden.json</c>, llama.cpp 36d818e16). Ported from llama.cpp <c>src/models/ernie4-5-moe.cpp</c>: Llama-style
/// attention (NORM RoPE), a dense first block, then MoE blocks with 64 experts (6 used) and two shared experts; softmax gating whose top-k choice uses
/// the selection bias (<c>exp_probs_b</c>, <see cref="OpenTail.Stingray.Core.ModelGraph.MoeSelectionBiasOnSoftmax"/>) and top-k normalisation.
/// </summary>
internal static class ErnieMoeArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "ernie4_5-moe",
        Traits = new() { NormalizeMoeTopKWeightsByDefault = true },
        // Softmax routing with the selection bias: the bias chooses the experts, the weights are the unbiased probabilities.
        ApplyModelSemantics = ctx => ctx.Baseline with { MoeSelectionBiasOnSoftmax = true },
        Status = AdmissionStatus.Admitted,
        StatusAnchor = "ERNIE 4.5 21B-A3B MoE (`ernie4_5-moe`)",
        EvidenceDoc = "docs/STATUS.md",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
