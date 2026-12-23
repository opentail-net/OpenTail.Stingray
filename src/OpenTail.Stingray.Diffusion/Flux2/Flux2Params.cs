namespace OpenTail.Stingray.Diffusion.Flux2;

/// <summary>
/// Architectural hyperparameters for the FLUX.2 (Klein &amp; Kontext) multi-reference foundation model.
/// Supports multi-image conditioning, contextual editing, and 3D Context RoPE.
/// </summary>
/// <remarks>
/// Values below are confirmed against the real downloaded checkpoint's own tensor shapes
/// (models/_models/flux2-dev-Q4_K_S.gguf, 299 tensors, via `stingray list-tensors`) and
/// cross-checked against an external report of BFL's real flux2/src/flux2/model.py source
/// (not yet independently re-verified against a vendored reference under examples/ per this
/// project's CLAUDE.md rule 8 -- do that before relying on this for numeric golden-parity work).
/// See docs/done/087-flux2-implementation-plan.md for the full derivation.
/// </remarks>
public sealed record Flux2Params
{
    /// <summary>Image latent channels per 2x2 patch (128 = 2x2 patch x 32 latent channels -- FLUX.2's VAE has 32 latent channels, double FLUX.1's 16; confirmed via img_in.weight [128,6144]).</summary>
    public int InChannels { get; init; } = 128;

    /// <summary>Output velocity channels (128, matches InChannels -- confirmed via final_layer.linear.weight [6144,128]).</summary>
    public int OutChannels { get; init; } = 128;

    /// <summary>FLUX.2 has no CLIP pooled-vector conditioning at all (no vector_in/y_in-style tensor in the checkpoint) -- unlike FLUX.1. Kept at 0/unused; do not wire a CLIP pooled embed for FLUX.2.</summary>
    public int VecInDim { get; init; } = 0;

    /// <summary>Sequence text embedding dimension: 3 concatenated Mistral-Small-3.2-24B-Instruct hidden-layer activations (5120 each, layers 10/20/30 per external report), NOT T5. Confirmed via txt_in.weight [15360,6144].</summary>
    public int ContextInDim { get; init; } = 15360;

    /// <summary>Transformer hidden embedding dimension D. Confirmed via img_attn.proj.weight [6144,6144] and every block tensor.</summary>
    public int HiddenSize { get; init; } = 6144;

    /// <summary>MLP expansion ratio for the gated FFN's hidden width (mlp_hidden_dim = HiddenSize * MlpRatio = 18432). Confirmed via img_mlp up-proj [6144,36864]=2x18432 and down-proj [18432,6144] (SiLU-gated: up-proj produces 2x mlp_hidden_dim, split into two 18432-wide halves, SiLU(a)*b gated down to 18432 before the down-projection) -- NOT a plain GELU MLP like FLUX.1.</summary>
    public float MlpRatio { get; init; } = 3.0f;

    /// <summary>Number of attention heads (HeadDim = 128, confirmed via key_norm.scale/query_norm.scale [128]; 6144/128=48).</summary>
    public int NumHeads { get; init; } = 48;

    /// <summary>Number of double-stream transformer blocks (confirmed by direct count: double_blocks.{0..7}).</summary>
    public int DepthDoubleBlocks { get; init; } = 8;

    /// <summary>Number of single-stream unified blocks (confirmed by direct count: single_blocks.{0..47}).</summary>
    public int DepthSingleBlocks { get; init; } = 48;

    /// <summary>4D Context RoPE axial dimensions [t, h, w, l] (frame/time, height, width, sequence-local) -- NOT FLUX.1's 3-axis [16,56,56] scheme. Confirmed against real BFL source (examples/flux2/src/flux2/model.py: `axes_dim: list[int] = [32, 32, 32, 32]`, sum=128=HeadDim). The extra "t" axis is used for multi-reference-image temporal offsetting (examples/flux2/src/flux2/sampling.py's `encode_image_refs`/`scatter_ids`); plain text-to-image (no reference images) uses a constant/zero t-coordinate.</summary>
    public int[] AxesDim { get; init; } = [32, 32, 32, 32];

    /// <summary>Base theta for RoPE frequency calculation. Confirmed against real BFL source: `theta: int = 2000` -- NOT FLUX.1's 10000.</summary>
    public float Theta { get; init; } = 2000.0f;

    /// <summary>FLUX.2's linears are bias-free -- no .bias tensor exists alongside any .qkv.weight/.proj.weight/mlp linear/final_layer.linear in the checkpoint, unlike FLUX.1.</summary>
    public bool QkvBias { get; init; } = false;

    /// <summary>Whether guidance embedding MLP is active (confirmed: guidance_in.in_layer.weight/out_layer.weight both present).</summary>
    public bool GuidanceEmbed { get; init; } = true;

    /// <summary>FLUX.2 Klein 4B (distilled, Apache-2.0). Values from black-forest-labs/FLUX.2-klein-4B transformer/config.json:
    /// attention_head_dim 128, num_attention_heads 24 (hidden 3072), num_layers 5 double, num_single_layers 20,
    /// joint_attention_dim 7680 (three Qwen3-4B hidden layers of 2560), mlp_ratio 3.0, guidance_embeds false.
    /// The other fields keep their defaults, which match this config (in/out 128, axes [32,32,32,32], theta 2000, no bias).
    /// The root single-file checkpoint flux-2-klein-4b.safetensors uses the same BFL tensor names as the dev layout.</summary>
    public static Flux2Params Klein4B { get; } = new()
    {
        HiddenSize = 3072,
        NumHeads = 24,
        DepthDoubleBlocks = 5,
        DepthSingleBlocks = 20,
        ContextInDim = 7680,
        MlpRatio = 3.0f,
        GuidanceEmbed = false,
    };

    /// <summary>FLUX.2 Klein 9B (distilled). Sizes from the tensors of flux-2-klein-9b (8 double and 24 single blocks, width 4096,
    /// context 12288: three Qwen3-8B hidden layers of 4096). The rest is as in the 4B, and the tensor names are the same.</summary>
    public static Flux2Params Klein9B { get; } = new()
    {
        HiddenSize = 4096,
        NumHeads = 32,
        DepthDoubleBlocks = 8,
        DepthSingleBlocks = 24,
        ContextInDim = 12288,
        MlpRatio = 3.0f,
        GuidanceEmbed = false,
    };

    /// <summary>Which Klein these weights are: the 4B stops at single block 19.</summary>
    public static Flux2Params KleinOf(IWeightLoader weights) => weights.Contains("single_blocks.20.linear1.weight") ? Klein9B : Klein4B;
    public int HeadDim => HiddenSize / Math.Max(1, NumHeads);
}
