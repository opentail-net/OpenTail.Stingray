namespace OpenTail.Stingray.Engine;

/// <summary>
/// <c>nanbeige</c> (Nanbeige4.2-3B; Tdamre/Nanbeige4.2-3B-GGUF at revision 128d8e87, Q8_0). <b>NOT admitted</b> (CLAUDE.md rule 14): ported
/// from llama.cpp 36d818e16 <c>src/models/nanbeige.cpp</c>, not yet verified against a golden. A llama-style block: RMSNorm, GQA with an explicit
/// head dimension (128, from <c>attention.key_length</c>), interleaved RoPE (the reference's NORM group), a SiLU-gated FFN, no biases, and a separate
/// output. This checkpoint stores 22 physical blocks that run twice (<c>nanbeige.loop_count</c> 2, with <c>block_count</c> 44). The pinned
/// reference (36d818e16) reads <c>nanbeige.num_loops</c> instead, expects 44 blocks, and refuses the file ("tensor blk.22.attn_norm.weight not
/// found"), so there is no independent golden. Layer looping is not implemented here.
/// </summary>
internal static class NanbeigeArchitecture
{
    public static readonly ArchitectureDescriptor Descriptor = new()
    {
        Id = "nanbeige",
        Status = AdmissionStatus.NotAdmitted,
        EvidenceDoc = "docs/2-coverage/2026-11-28-nanbeige-port-plan.md",
        // Ported, not verified (CLAUDE.md rule 14). Admission needs a llama.cpp 36d818e16 golden on the same checkpoint.
        RefusalReason = "Blocked: the checkpoint stores 22 physical blocks run twice (loop_count 2); layer looping is not implemented, and the pinned llama.cpp 36d818e16 cannot load it (no golden).",
        CreateForwardPass = CommonForwardPassFactory.CreateDense,
    };
}
