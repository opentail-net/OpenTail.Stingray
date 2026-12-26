namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>inkling2_loop</c> (Inkling 2 Mini, 26.1B with 128 experts, 24 layers of which 12 run three times). <b>NOT admitted</b> (CLAUDE.md rule 14): ported on
/// 2026-12-26 from llama.cpp <c>src/models/inkling2.cpp</c> and <c>inkling2-loop.cpp</c>. A forward pass of its own (<see cref="Inkling2ForwardPass"/>).
/// </summary>
internal static class Inkling2Architecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "inkling2_loop",
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-12-26-inkling2-port-plan.md",
        RefusalReason = "Ported from llama.cpp inkling2-loop.cpp, not yet verified against a golden on a real checkpoint.",
        SupportedBackends = SupportedBackends.Cpu,
        BackendLimitation = "CPU only: the convolutions, the mixes over depth and the loop exist only in the family's own CPU pass.",
        SupportsContinuousBatching = false,
        DefaultContextTokens = 32_768,
        PrefillChunkTokens = Inkling2ForwardPass.Chunk,
        CreateForwardPass = ctx => new Inkling2ForwardPass(ctx.Probe.Gguf ?? throw new InvalidOperationException("inkling2_loop needs a GGUF model."), ctx.ContextSize),
        // The golden verifier runs this same class (not the dense pass), so admit-arch --golden tests the code the CLI runs.
        CreateGoldenPass = (model, maxContext) => new Inkling2ForwardPass(model, maxContext),
    };
}
