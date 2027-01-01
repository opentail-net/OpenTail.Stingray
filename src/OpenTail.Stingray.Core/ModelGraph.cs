namespace OpenTail.Stingray.Core;

/// <summary>
/// Represents the full computation graph of a loaded model.
/// Layers are stored in execution order; weights are resolved lazily.
/// </summary>
public sealed class ModelGraph
{
    public string Architecture { get; init; } = string.Empty;
    public ModelHyperparams Hyperparams { get; init; } = new();
    public IReadOnlyList<ModelLayer> Layers { get; init; } = [];
    public IReadOnlyDictionary<string, GgufTensorInfo> WeightIndex { get; init; } =
        new Dictionary<string, GgufTensorInfo>();
}

public sealed record ModelHyperparams
{
    public int VocabSize { get; init; }
    public int ContextLength { get; init; }
    public int EmbeddingDim { get; init; }
    public int NumLayers { get; init; }
    public int NumHeads { get; init; }
    public int NumKvHeads { get; init; }
    public int IntermediateDim { get; init; }

    /// <summary>Per-layer feed-forward widths (layerwise scaling), or null when every layer shares
    /// <see cref="IntermediateDim"/>. Set by the architecture descriptor, not by the generic reader: the generic reader keeps
    /// <see cref="IntermediateDim"/> as before, so other families' arrays are unchanged.</summary>
    public IReadOnlyList<int>? LayerIntermediateDim { get; init; }

    /// <summary>
    /// Attention head dimension. For most models this equals EmbeddingDim / NumHeads,
    /// but some architectures (e.g. Qwen3-MoE) use a larger head dim stored in
    /// {arch}.attention.key_length metadata.
    /// </summary>
    public int HeadDim { get; init; }

    public float RmsNormEps { get; init; } = 1e-5f;
    public float RopeTheta { get; init; } = 10_000f;

    /// <summary>
    /// Scalar multiplier applied to the token embeddings before they enter the
    /// transformer trunk. Gemma 4 multiplies by <c>sqrt(EmbeddingDim)</c>; Granite and
    /// MiniCPM read an explicit <c>{arch}.embedding_scale</c> metadata value (Granite
    /// 3.3 2B ships 12.0). Defaults to 1 (no scaling) for every other architecture.
    /// </summary>
    public float EmbeddingScale { get; init; } = 1f;

    /// <summary>
    /// Whether <see cref="EmbeddingScale"/> also applies to precomputed (image/audio) embeddings fed through
    /// <c>ForwardEmbedding</c>. True for the Granite family, whose scale is llama.cpp's
    /// <c>hparams.f_embedding_scale</c>, applied in <c>build_inp_embd</c> to token AND raw-embedding input
    /// (llama-graph.cpp; deepstack models excepted). False for Gemma's sqrt(n_embd), which gemma graphs apply to
    /// token lookups only. Missing until 2026-09-27: Granite Vision's image embeddings entered 12x too small.
    /// </summary>
    public bool ScaleRawEmbeddings { get; init; }

    /// <summary>
    /// Granite 4.0 Vision deepstack (<c>{arch}.deepstack_mapping</c>, one entry per layer): a multimodal input row
    /// is <c>(1 + NumDeepstack) * EmbeddingDim</c> wide; slice 0 is the input embedding and, before layer
    /// <c>il &gt; 0</c> with <c>mapping[il] &gt;= 0</c>, slice <c>mapping[il]</c> is added to the hidden state
    /// (llama.cpp src/models/granite.cpp). Qwen3-VL gets a synthesized mapping from <c>n_deepstack_layers</c>. Null otherwise.
    /// </summary>
    public IReadOnlyList<int>? DeepstackMapping { get; init; }

    /// <summary>Number of distinct deepstack slices (0 when <see cref="DeepstackMapping"/> is null).</summary>
    public int NumDeepstack => DeepstackMapping is null ? 0 : DeepstackMapping.Where(v => v >= 0).Distinct().Count();

    /// <summary>
    /// Cap value for the final-logits softcap (<c>x = tanh(x/cap) * cap</c>).
    /// 0 disables softcapping (default for non-Gemma architectures). Gemma 4 = 30.0.
    /// </summary>
    public float FinalLogitSoftcap { get; init; }

    /// <summary>
    /// Cap value for attention-logit softcapping applied to the scaled Q.K scores before the softmax
    /// (<c>s = cap * tanh(s / cap)</c>). 0 disables it (every architecture except Gemma 2, which uses 50.0).
    /// Only the CPU attention paths implement it; an architecture that sets it must be restricted to the CPU backend.
    /// </summary>
    public float AttnLogitSoftcap { get; init; }

    /// <summary>
    /// Scalar multiplier applied to a sublayer's output (attention output and FFN
    /// output, independently) immediately before it is added to the residual stream.
    /// Granite-family models (<c>models/granite.cpp</c>'s <c>build_layer_ffn</c>, shared
    /// verbatim by MiniCPM) apply this at both residual adds. Defaults to 1 (no scaling).
    /// </summary>
    public float ResidualScale { get; init; } = 1f;

    /// <summary>
    /// Explicit attention softmax scale (<c>kq_scale</c>), overriding the usual
    /// <c>1/sqrt(HeadDim)</c>. 0 means "no override — use the default". Granite reads
    /// <c>{arch}.attention.scale</c> (3.3 2B ships 0.015625 = 1/64, not 1/sqrt(64)=0.125).
    /// </summary>
    public float AttentionScaleOverride { get; init; }

    /// <summary>
    /// ALiBi <c>{arch}.attention.max_alibi_bias</c> (jais = 8). 0 = no ALiBi. When &gt; 0 every attention head adds
    /// <c>slope_h * (keyPos - queryPos)</c> to its raw scores (ggml_soft_max_ext's <c>max_bias</c>; slopes via
    /// <see cref="AlibiSlope"/>) and the model uses no RoPE.
    /// </summary>
    public float AlibiMaxBias { get; init; }

    /// <summary>BLOOM: a LayerNorm (<c>token_embd_norm</c>) on the token embedding before layer 0 (llama.cpp bloom.cpp, <c>tok_norm</c>).
    /// Set by the architecture descriptor's semantics; false for every other model.</summary>
    public bool EmbeddingLayerNorm { get; init; }

    /// <summary>The QKV clamp value (<c>attention.clamp_kqv</c>): Q, K and V are clamped to [-c, c] after their bias add
    /// (llama.cpp <c>build_qkv</c>). Read for MPT only; the forward pass refuses a positive value until the clamp is implemented.</summary>
    public float AttentionClampKqv { get; init; }

    /// <summary>ggml_soft_max_ext's per-head ALiBi slope: <c>m0^(h+1)</c> for the first power-of-two block of heads, <c>m1^(2*(h-n)+1)</c> after.</summary>
    public static float AlibiSlope(float maxBias, int numHeads, int head)
    {
        int nLog2 = 1 << (int)MathF.Floor(MathF.Log2(numHeads));
        float m0 = MathF.Pow(2f, -maxBias / nLog2);
        float m1 = MathF.Pow(2f, -(maxBias / 2f) / nLog2);
        return head < nLog2 ? MathF.Pow(m0, head + 1) : MathF.Pow(m1, 2 * (head - nLog2) + 1);
    }

    /// <summary>
    /// Scalar multiplier applied to the final logits after the output projection.
    /// Granite/MiniCPM declare a GGUF <c>{arch}.logit_scale</c> that llama.cpp DIVIDES
    /// by (<c>ggml_scale(cur, 1/f_logit_scale)</c>), so this field already carries the
    /// reciprocal — <see cref="ModelHyperparams"/> callers just multiply by it. Command-R
    /// uses the opposite convention (multiplies by the raw value directly); it is not
    /// wired here since no small Command-R checkpoint has been validated yet. Defaults to
    /// 1 (no scaling).
    /// </summary>
    public float LogitScale { get; init; } = 1f;

    /// <summary>
    /// RoPE base frequency used by sliding-window-attention layers. Gemma 4 mixes
    /// two RoPE bases: <see cref="RopeTheta"/> (1e6 for global layers) and this
    /// value (1e4 for SWA layers). 0 when the model has only one RoPE base.
    /// </summary>
    public float RopeThetaSwa { get; init; }

    /// <summary>
    /// Whether the model has bias terms on the Q/K/V attention projections (e.g. Qwen models).
    /// Detected at load time by probing for "blk.0.attn_q.bias" in the GGUF tensor index.
    /// </summary>
    public bool HasAttnBias { get; init; }

    /// <summary>
    /// Whether the model also carries a bias on the attention <em>output</em> projection
    /// (<c>blk.*.attn_output.bias</c>). Qwen2 has Q/K/V bias but no output-projection bias,
    /// so this is probed independently of <see cref="HasAttnBias"/> (and is only ever true
    /// when <see cref="HasAttnBias"/> is). Mirrors llama.cpp treating <c>bo</c> as optional.
    /// </summary>
    public bool HasAttnOutputBias { get; init; }

    /// <summary>
    /// Whether the model carries learned biases on its attention-norm, FFN-norm, and
    /// output-norm tensors — i.e. uses LayerNorm (mean/variance-normalize + learned
    /// scale/bias) rather than the RMSNorm path. GPT-NeoX/Pythia is the first user.
    /// Detected at load time by probing for "blk.0.attn_norm.bias".
    /// </summary>
    public bool HasNormBias { get; init; }

    /// <summary>
    /// Whether the model's norm uses true LayerNorm math (mean-subtract + variance-normalize)
    /// rather than RMSNorm (no mean-subtraction), independent of whether a learned bias exists.
    /// Always true when <see cref="HasNormBias"/> is (a bias tensor implies LayerNorm), but also
    /// true for architectures like Command-R (cohere2) that use LayerNorm with a learned scale
    /// but NO bias tensor at all — a fact llama.cpp's graph hardcodes per-architecture
    /// (<c>LLM_NORM</c> vs <c>LLM_NORM_RMS</c> in <c>build_norm</c>), not something a GGUF's
    /// tensor inventory can distinguish on its own (a weight-only norm tensor looks identical
    /// whether the architecture intends RMSNorm or bias-less LayerNorm), hence the arch-string
    /// check rather than tensor-presence detection.
    /// </summary>
    public bool UsesLayerNorm { get; init; }

    /// <summary>
    /// Whether the norm has NEITHER a learned scale NOR a bias — pure mean-subtract +
    /// variance-normalize with no parameters at all. OLMo v1 (<c>src/models/olmo.cpp</c>:
    /// <c>build_norm(inpL, NULL, NULL, LLM_NORM, il)</c>) is the only known user: its GGUF ships
    /// no <c>attn_norm</c>/<c>ffn_norm</c>/<c>output_norm</c> tensor at all. Distinct from
    /// <see cref="UsesLayerNorm"/> (which still implies a learned weight tensor exists) — when
    /// this is true, <see cref="UsesLayerNorm"/> is irrelevant, since there is no weight to decide
    /// LayerNorm-vs-RMSNorm math for; the norm is unconditionally
    /// <c>SimdKernels.PureLayerNorm</c>. Not detectable from tensor presence alone, since a
    /// missing norm tensor is the SAME signal OLMo2 uses for "no pre-norm at all, sandwich-normed
    /// on the output instead" — needs the arch-string check to disambiguate.
    /// </summary>
    public bool UsesUnweightedNorm { get; init; }

    /// <summary>
    /// Whether the dense FFN carries biases on both the up and down projections
    /// (<c>blk.*.ffn_up.bias</c> / <c>blk.*.ffn_down.bias</c>). GPT-NeoX pairs this with a
    /// non-gated GELU FFN: <c>down(gelu(up(x) + bUp)) + bDown</c> — the up bias goes inside
    /// the activation, not after it.
    /// </summary>
    public bool HasFfnBias { get; init; }

    /// <summary>
    /// Whether attention and FFN both read the SAME incoming residual and their outputs are
    /// summed with it three ways (<c>x + attn(ln1(x)) + ffn(ln2(x))</c>), rather than the
    /// ordinary sequential residual (<c>x1 = x + attn(ln1(x)); out = x1 + ffn(ln2(x1))</c>).
    /// GPT-NeoX-family models read this from GGUF metadata (<c>gptneox.use_parallel_residual</c>,
    /// llama.cpp's <c>LLM_KV_USE_PARALLEL_RESIDUAL</c>); Pythia checkpoints always set it true.
    /// </summary>
    public bool UseParallelResidual { get; init; }

    /// <summary>
    /// Whether the model has per-head Q/K RMSNorm (e.g. Qwen3).
    /// Detected at load time by probing for "blk.0.attn_q_norm.weight" in the GGUF tensor index.
    /// </summary>
    public bool HasQkNorm { get; init; }

    /// <summary>
    /// Whether QK-norm uses a per-channel learned weight of size <c>numHeads * headDim</c>
    /// (OLMoE) rather than a single <c>headDim</c> vector shared across heads (Qwen3).
    /// Detected at load time from <c>blk.0.attn_q_norm.weight</c>'s element count.
    /// Only meaningful when <see cref="HasQkNorm"/> and <see cref="UseL2QkNorm"/> is false.
    /// </summary>
    public bool IsPerChannelQkNorm { get; init; }

    // ── MoE (Mixture of Experts) ──

    /// <summary>Whether this model uses Mixture of Experts architecture.</summary>
    public bool IsMoE { get; init; }

    /// <summary>Total number of experts per layer (e.g. 16 for Llama 4 Scout).</summary>
    public int NumExperts { get; init; }

    /// <summary>Number of experts activated per token (e.g. 1 for Llama 4 Scout, 2 for Mixtral).</summary>
    public int NumActiveExperts { get; init; }

    /// <summary>FFN dimension per expert (may differ from IntermediateDim which is the shared FFN dim).</summary>
    public int ExpertIntermediateDim { get; init; }

    /// <summary>Shared-expert FFN width (rows of ffn_gate_shexp): n_shared_experts x expert dim for
    /// DeepSeek-V2 (2 x 1408 = 2816 on V2-Lite), shared_expert_intermediate_size for Qwen2-MoE —
    /// NOT <see cref="ExpertIntermediateDim"/>. 0 without a shared expert.</summary>
    public int SharedExpertIntermediateDim { get; init; }

    /// <summary>Whether the model has a shared expert that runs on every token (e.g. Llama 4, DeepSeek-V2).</summary>
    public bool HasSharedExpert { get; init; }

    /// <summary>Number of shared experts per MoE layer (e.g. 2 for DeepSeek-V2).</summary>
    public int NumSharedExperts { get; init; }

    /// <summary>Number of leading dense blocks before MoE layers begin (e.g. 1 for DeepSeek-V2).</summary>
    public int LeadingDenseBlockCount { get; init; }

    /// <summary>MLA (Multi-head Latent Attention) compressed KV rank (e.g. 512 for DeepSeek-V2).</summary>
    public int KvLoraRank { get; init; }

    /// <summary>
    /// MLA query LoRA rank (<c>attention.q_lora_rank</c>): Q = W_qb · RMSNorm(W_qa · x) instead of a
    /// plain W_q (0 = the "lite" layout with a plain attn_q).
    /// </summary>
    public int QLoraRank { get; init; }

    /// <summary>
    /// <c>expert_gating_func</c> (llama.cpp LLAMA_EXPERT_GATING_FUNC_TYPE): 0/1 softmax, 2 sigmoid
    /// (DeepSeek-V3 / Moonlight / Kimi-VL: sigmoid probabilities, selection biased by
    /// <c>exp_probs_b</c>, weights from the unbiased probabilities). Llama-4's own sigmoid
    /// semantics stay on <see cref="UseSigmoidGating"/>.
    /// </summary>
    public int ExpertGatingFunc { get; init; }

    /// <summary>
    /// MLA's per-head VALUE width ({arch}.attention.value_length), read separately from
    /// <see cref="HeadDim"/> (which is the Q/K width, {arch}.attention.key_length) because MLA's
    /// decompressed nope+rope Q/K width and its decompressed V width are independent GGUF keys --
    /// DeepSeek-V2-Lite ships key_length=192 (128 nope + 64 rope) and value_length=128, not equal
    /// by any structural necessity. 0 when absent (every non-MLA architecture).
    /// </summary>
    public int MlaVHeadDim { get; init; }

    /// <summary>
    /// YaRN RoPE scaling factor ({arch}.rope.scaling.factor, e.g. 40 for DeepSeek-V2-Lite).
    /// 1 (the default) means no scaling -- RopeYarnOrigCtxLen/RopeYarnLogMul are then unused.
    /// See ggml-cpu/ops.cpp rope_yarn() / rope_yarn_corr_dims() for the reference formula this
    /// mirrors (llama.cpp), and MlaAttention.cs / ForwardPass.cs's YaRN table builder for where
    /// it's applied. Only meaningful when {arch}.rope.scaling.type == "yarn".
    /// </summary>
    public float RopeYarnFactor { get; init; } = 1f;

    /// <summary>Original (pre-extension) training context length ({arch}.rope.scaling.original_context_length),
    /// used by the YaRN correction-range formula. Only meaningful when <see cref="RopeYarnFactor"/> &gt; 1.</summary>
    public int RopeYarnOrigCtxLen { get; init; }

    /// <summary>YaRN correction-range betas ({arch}.rope.scaling.yarn_beta_fast / yarn_beta_slow). llama.cpp reads both from
    /// the GGUF with defaults 32 and 1; they set the low/high dimension bounds of the YaRN ramp (Laguna declares 64 / 1).</summary>
    public float RopeYarnBetaFast { get; init; } = 32f;
    public float RopeYarnBetaSlow { get; init; } = 1f;

    /// <summary>True when {arch}.rope.scaling.type is "yarn". llama.cpp then enables the YaRN ramp on the full-attention layers
    /// (ext_factor = 1) and leaves SWA layers on plain RoPE.</summary>
    public bool RopeScalingYarn { get; init; }

    /// <summary>{arch}.rope.scaling.attn_factor: magnitude scale baked into every RoPE cos/sin
    /// (llama-context.cpp multiplies it into yarn_attn_factor unconditionally). Phi-3.5 LongRoPE
    /// ships 1.19024; 1 when absent.</summary>
    public float RopeAttnFactor { get; init; } = 1f;

    /// <summary>
    /// DeepSeek2-specific YaRN attention-score correction ({arch}.rope.scaling.yarn_log_multiplier).
    /// Unlike the rest of the YaRN parameters (which feed the RoPE cos/sin table itself), this one
    /// ONLY scales the attention softmax's kq_scale (see deepseek2.cpp's mscale/attn_factor_org
    /// derivation) -- 0 (the default) leaves kq_scale at the standard YaRN-adjusted value with no
    /// further correction.
    /// </summary>
    public float RopeYarnLogMul { get; init; }

    /// <summary>
    /// Whether MoE router top-k weights should be renormalized to sum to 1 after
    /// selecting the top-k experts. Most architectures (Qwen3-MoE, Mixtral) do.
    /// OLMoE was trained with <c>norm_topk_prob=false</c> and uses the raw
    /// post-softmax probabilities directly — renormalizing produces wrong outputs.
    /// </summary>
    public bool NormalizeMoeTopKWeights { get; init; } = true;

    /// <summary>
    /// Multiplier applied to every routed expert's weight after top-k selection (and after
    /// renormalization, if <see cref="NormalizeMoeTopKWeights"/> applies) — llama.cpp's
    /// <c>{arch}.expert_weights_scale</c> ("routed_scaling_factor" in the source HF config).
    /// 1 (no-op) for architectures that don't declare it. DeepSeek-V2/V3 declare a non-1 value
    /// on the larger checkpoints; applying only <see cref="NormalizeMoeTopKWeights"/> without
    /// this scale still produces a wrong overall MoE magnitude for those.
    /// </summary>
    public float ExpertWeightsScale { get; init; } = 1f;

    // ── NoPE (No Positional Encoding) ──

    /// <summary>
    /// Every Nth layer skips RoPE (NoPE). 0 = all layers use RoPE.
    /// Llama-4: step=4 → layers 3,7,11,... (0-indexed where (layer+1)%4==0) use NoPE.
    /// </summary>
    public int NoRopeLayerStep { get; init; }

    /// <summary>
    /// Whether the MoE router uses sigmoid gating instead of softmax (e.g. Llama-4).
    /// </summary>
    public bool UseSigmoidGating { get; init; }

    /// <summary>
    /// Whether a softmax-gated MoE router also adds the per-expert selection bias (<c>exp_probs_b</c>) to the probabilities for the
    /// top-k argmax, leaving the weights unbiased (llama.cpp build_moe_ffn; ERNIE 4.5 MoE). The sigmoid path always uses the bias.
    /// </summary>
    public bool MoeSelectionBiasOnSoftmax { get; init; }

    /// <summary>
    /// Whether QK-norm uses pure RMS norm (L2 normalize) without learned weights.
    /// Llama-4 uses Llama4TextL2Norm (pure RMS norm); Qwen3 uses weighted RMS norm.
    /// </summary>
    public bool UseL2QkNorm { get; init; }

    /// <summary>
    /// Whether WEIGHTED QK-norm (a learned RMSNorm, not <see cref="UseL2QkNorm"/>'s pure L2) is
    /// applied AFTER RoPE rather than before. Qwen3's convention (the default this engine assumes
    /// when <see cref="HasQkNorm"/> is set) norms then rotates; Hunyuan-Dense's graph
    /// (<c>hunyuan-vl.cpp</c>, shared by the dense variant) rotates Q/K first and applies its
    /// learned <c>attn_q_norm</c>/<c>attn_k_norm</c> to the ALREADY-ROTATED vectors — a timing
    /// this engine had no combination for until Hunyuan-Dense: Llama-4's after-RoPE case
    /// (<see cref="UseL2QkNorm"/>) is unweighted, and every weighted case before this one normed
    /// before RoPE.
    /// </summary>
    public bool QkNormAfterRope { get; init; }

    /// <summary>
    /// True for NEOX-style RoPE (rotates dim pairs (i, i + headDim/2)).
    /// False for LLaMA-style "normal" RoPE (rotates consecutive pairs (2i, 2i+1)).
    /// Qwen2/Qwen3, Phi, Gemma, Falcon, and most non-LLaMA architectures use NEOX.
    /// LLaMA, Mistral, SmolLM, Granite, and DeepSeek use the interleaved convention.
    /// </summary>
    public bool IsNeoxRope { get; init; }

    /// <summary>
    /// M-RoPE section sizes in dimension PAIRS (<c>{arch}.rope.dimension_sections</c>, e.g. [16, 24, 24, 0]
    /// for PaddleOCR-VL) for the text decoders llama.cpp runs with <c>LLAMA_ROPE_TYPE_MROPE</c>
    /// (qwen2vl, paddleocr). Only matters when image tokens carry 2D positions
    /// (<c>ForwardPass.AddMRopeImage</c>); for text every section sees the same position. Null otherwise.
    /// </summary>
    public IReadOnlyList<int>? RopeSections { get; init; }

    /// <summary>
    /// True for llama.cpp's <c>LLAMA_ROPE_TYPE_IMROPE</c> (qwen3vl, qwen3vlmoe): <see cref="RopeSections"/> are
    /// interleaved over the pairs (pair i -> t, h, w by i % 3) instead of laid out as contiguous blocks.
    /// </summary>
    public bool RopeSectionsInterleaved { get; init; }

    /// <summary>
    /// Which M-RoPE position component rotates dimension pair <paramref name="pair"/>: 0 = t, 1 = h, 2 = w,
    /// 3 = the extra component, which is 0 for text tokens (llama-graph.cpp <c>llm_graph_input_pos::set_input</c>).
    /// Mirrors ggml-cpu <c>ggml_mrope_cache_init</c> for MROPE and IMROPE.
    /// </summary>
    public int MRopeComponent(int pair)
    {
        var s = RopeSections!;
        int s0 = s[0], s1 = s.Count > 1 ? s[1] : 0, s2 = s.Count > 2 ? s[2] : 0, s3 = s.Count > 3 ? s[3] : 0;
        int sector = pair % Math.Max(1, s0 + s1 + s2 + s3);
        if (RopeSectionsInterleaved)
        {
            if (sector % 3 == 1 && sector < 3 * s1) return 1;
            if (sector % 3 == 2 && sector < 3 * s2) return 2;
            if (sector % 3 == 0 && sector < 3 * s0) return 0;
            return 3;
        }
        return sector < s0 ? 0 : sector < s0 + s1 ? 1 : sector < s0 + s1 + s2 ? 2 : 3;
    }

    /// <summary>
    /// Number of head dims that receive RoPE rotation. Default equals HeadDim (full RoPE).
    /// Some architectures (notably qwen35moe) use partial RoPE where only the first
    /// <see cref="RopeDim"/> dims of each head are rotated and the rest pass through.
    /// </summary>
    public int RopeDim { get; init; }

    // ── Hybrid Gated DeltaNet + Attention (qwen35moe) ──

    /// <summary>
    /// True for hybrid models whose trunk interleaves recurrent (Gated DeltaNet / SSM-named)
    /// blocks with full softmax-attention blocks. Drives layer-by-layer dispatch.
    /// </summary>
    public bool IsHybridSsm { get; init; }

    /// <summary>
    /// Per-layer block type. <c>null</c> for non-hybrid models (every layer is Attention).
    /// Indexed by absolute layer number (0..NumLayers-1).
    /// </summary>
    public IReadOnlyList<LayerType>? LayerTypes { get; init; }

    /// <summary>
    /// Gated DeltaNet configuration. Non-null iff <see cref="IsHybridSsm"/> is true.
    /// Holds per-head dims, group count, conv kernel, and rank — the parameters of the
    /// recurrent block. Despite the GGUF prefix <c>ssm.*</c>, the math is delta-rule
    /// linear attention with a 2D matrix state per head, NOT Mamba selective scan.
    /// </summary>
    public GdnConfig? Gdn { get; init; }

    /// <summary>Mamba-2 mixer configuration for Mamba-2 hybrids (<c>granitehybrid</c>) and the parallel Falcon-H1 family; null otherwise.</summary>
    public Mamba2Config? Mamba2 { get; init; }

    /// <summary>True for Falcon-H1-style layers: every layer runs attention and the Mamba-2 mixer on the same normed input
    /// and adds both outputs before the residual. <see cref="IsMamba2Layer"/> stays null for these models.</summary>
    public bool Mamba2ParallelWithAttention { get; init; }

    /// <summary>Per-layer: true where the layer is a Mamba-2 mixer instead of attention (its
    /// <c>attention.head_count_kv</c> entry is 0). Null for non-Mamba-2 models.</summary>
    public IReadOnlyList<bool>? IsMamba2Layer { get; init; }

    /// <summary>True when some layers carry what they have read in a running state of their own (Mamba, short convolution, Kimi Delta Attention), which a pass holds once.</summary>
    public bool HasRecurrentLayers => Mamba2ParallelWithAttention || (IsMamba2Layer ?? IsMamba1Layer ?? IsShortConvLayer ?? IsKdaLayer) is not null;

    /// <summary>
    /// Kimi Delta Attention layers (bailingmoe3): true where the GGUF's <c>attention.head_count_kv</c> is 0 and the model
    /// declares <c>{arch}.kda.head_dim</c>. Null for every other model. These layers replace attention with the KDA mixer.
    /// </summary>
    public IReadOnlyList<bool>? IsKdaLayer { get; init; }

    /// <summary>KDA head dim (<c>{arch}.kda.head_dim</c>, 128 for bailingmoe3); the KDA state is <c>heads x dim x dim</c>.</summary>
    public int KdaHeadDim { get; init; }

    /// <summary>Causal conv width of the KDA q, k and v projections (<c>{arch}.ssm.conv_kernel</c>).</summary>
    public int KdaConvKernel { get; init; }

    /// <summary>
    /// Mamba-1 recurrent layers (Jamba): true where the GGUF's <c>attention.head_count_kv</c> is 0 and the descriptor declares
    /// <see cref="HybridKind.Mamba1"/>. Null for every other model.
    /// </summary>
    public IReadOnlyList<bool>? IsMamba1Layer { get; init; }

    /// <summary>Mamba-1 channel count (<c>{arch}.ssm.inner_size</c>, d_inner).</summary>
    public int Mamba1InnerSize { get; init; }

    /// <summary>Mamba-1 state size per channel (<c>{arch}.ssm.state_size</c>, d_state).</summary>
    public int Mamba1StateSize { get; init; }

    /// <summary>Mamba-1 dt projection rank (<c>{arch}.ssm.time_step_rank</c>, dt_rank).</summary>
    public int Mamba1DtRank { get; init; }

    /// <summary>Mamba-1 causal conv width (<c>{arch}.ssm.conv_kernel</c>).</summary>
    public int Mamba1ConvKernel { get; init; }

    /// <summary>KDA decay gate lower bound (<c>{arch}.kda.gate_lower_bound</c>, -5); the gate is <c>lower * sigmoid(...)</c>.</summary>
    public float KdaGateLowerBound { get; init; }

    /// <summary>Per-layer: the layer is an MLP-only block with no attention/mixer (Nemotron-H). Null otherwise.</summary>
    public IReadOnlyList<bool>? HybridFfnOnlyLayer { get; init; }

    /// <summary>Per-layer: true where the layer is a Liquid LFM2 gated short-conv mixer instead of attention (its
    /// <c>attention.head_count_kv</c> entry is 0). Null for other models.</summary>
    public IReadOnlyList<bool>? IsShortConvLayer { get; init; }

    /// <summary>LFM2 <c>shortconv.l_cache</c>: the conv window, current token included.</summary>
    public int ShortConvKernel { get; init; }

    /// <summary>Per-layer: the layer has no FFN after its attention/mixer (Nemotron-H's single-sublayer attention
    /// and Mamba-2 blocks). Null otherwise.</summary>
    public IReadOnlyList<bool>? HybridNoFfnLayer { get; init; }

    /// <summary>GLM-4.5 (<c>glm4moe</c>): <c>blk.N.post_attention_norm</c> is the pre-FFN norm (applied to the
    /// post-attention residual), not a norm on the attention output.</summary>
    public bool PostAttnNormIsFfnNorm { get; init; }

    /// <summary>
    /// Number of Multi-Token Prediction (MTP) head layers stored at the end of the GGUF
    /// block stack. Read from <c>{arch}.nextn_predict_layers</c> (default 0 when absent).
    /// On disk these live at block indices <c>NumLayers..NumLayers+NumMtpLayers-1</c> —
    /// <see cref="NumLayers"/> already excludes them so the main forward loop stays clean.
    /// Used by MTP self-speculative decoding to draft N-ahead tokens per main forward.
    /// </summary>
    public int NumMtpLayers { get; init; }

    // ── Gemma 4 (sliding-window + per-layer head-dim + PLE) ──

    /// <summary>
    /// Sliding window size (in tokens) used by SWA layers. 0 when the model has
    /// no sliding-window attention. Gemma 4 = 512.
    /// </summary>
    public int SlidingWindowSize { get; init; }

    /// <summary>
    /// Llama 4 chunked attention (llama.cpp LLAMA_SWA_TYPE_CHUNKED, n_swa 8192): on the RoPE layers a query attends only to the keys of its own
    /// 8192-token chunk. 0 = none. The NoPE layers (every 4th) stay fully causal and instead scale Q by <see cref="AttnTempFactor"/>.
    /// </summary>
    public int AttentionChunkSize { get; init; }
    /// <summary>Llama 4 attention temperature tuning on NoPE layers: scale = log(floor((pos + offset) / floor) + 1) * AttnTempScale + 1. 0 = off.</summary>
    public float AttnTempScale { get; init; }
    public int AttnTempFloor { get; init; }
    public float AttnTempOffset { get; init; }

    /// <summary>
    /// The attention-window argument for <paramref name="layer"/> when it is chunked: <c>-AttentionChunkSize</c> (an encoding read by the attention
    /// kernels: values below -1 mean "keys from the start of the query's chunk"), or -1 for full causal attention.
    /// </summary>
    public int ChunkWindowCode(int layer) =>
        AttentionChunkSize > 0 && (NoRopeLayerStep == 0 || (layer + 1) % NoRopeLayerStep != 0) ? -AttentionChunkSize : -1;

    /// <summary>Q scale for a NoPE layer at <paramref name="position"/> (1 when temperature tuning is off).</summary>
    public float AttnTempFactor(int position) =>
        AttnTempScale == 0f || AttnTempFloor <= 0 ? 1f
            : MathF.Log(MathF.Floor((position + AttnTempOffset) / AttnTempFloor) + 1f) * AttnTempScale + 1f;

    /// <summary>
    /// Whether RoPE is applied ONLY on SWA (local) layers, with global layers getting NO
    /// rotary embedding at all — Command-R's (cohere2) convention, confirmed against
    /// <c>src/models/cohere2.cpp</c>: its attention block calls <c>ggml_rope_ext</c> only inside
    /// <c>if (is_swa) { ... }</c>, with no <c>else</c> branch for global layers. This is the
    /// opposite selection rule from Llama-4/SmolLM3's period-based <see cref="NoRopeLayerStep"/>
    /// (which is unconditional on layer index, not on SWA-ness), so it's a separate flag rather
    /// than a variant of that mechanism. Hardcoded per architecture, like
    /// <see cref="UseParallelResidual"/>'s Falcon/cohere2 case — llama.cpp bakes this into the
    /// graph rather than reading it from GGUF metadata.
    /// </summary>
    public bool RopeOnlySwaLayers { get; init; }

    /// <summary>
    /// Epsilon for the post-attention / post-FFN sandwich norms when it differs from
    /// <see cref="RmsNormEps"/>; 0 means "use RmsNormEps". Muse-Glimmer hardcodes 1e-8 in its
    /// graph (llama.cpp <c>src/models/muse-glimmer.cpp</c>: <c>post_norm_eps = 1e-8f</c>).
    /// </summary>
    public float PostNormEps { get; init; }

    /// <summary>
    /// Unweighted RMSNorm (eps = <see cref="RmsNormEps"/>) on the input embedding before the
    /// first layer — Muse-Glimmer (<c>build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)</c>).
    /// </summary>
    public bool InputEmbeddingRmsNorm { get; init; }

    /// <summary>
    /// Per-layer attention output gate: <c>attn *= sigmoid(attn_gate · attn_norm_out)</c> before
    /// the output projection (Muse-Glimmer, afmoe). Tensor <c>blk.N.attn_gate.weight</c>,
    /// [embDim → numHeads·headDim]. The CPU <c>ForwardPass</c> supports it on its per-token path only.
    /// </summary>
    public bool AttentionOutputGate { get; init; }

    /// <summary>
    /// Granularity of <see cref="AttentionOutputGate"/>. False: one sigmoid per element, gate tensor
    /// [embDim → numHeads·headDim] (Muse-Glimmer, afmoe). True: one sigmoid per head, gate tensor
    /// [embDim → numHeads], broadcast over that head's headDim values (Spark-X, llama.cpp spark2-5.cpp).
    /// Only meaningful when <see cref="AttentionOutputGate"/> is set.
    /// </summary>
    public bool AttentionOutputGatePerHead { get; init; }

    /// <summary>
    /// Gate activation: <c>false</c> applies sigmoid (Muse-Glimmer, afmoe, Spark-X, LFM3); <c>true</c> applies softplus
    /// (Laguna: <c>ggml_softplus</c> on <c>attn_gate</c>, laguna.cpp). Only meaningful with <see cref="AttentionOutputGate"/>.
    /// </summary>
    public bool AttentionOutputGateSoftplus { get; init; }

    /// <summary>
    /// Per-layer query head count (Laguna-XS: 48 on full-attention layers, 64 on SWA layers, from the array form of
    /// <c>attention.head_count</c>). <c>null</c> when every layer uses <see cref="NumHeads"/>; otherwise <see cref="NumHeads"/>
    /// is the maximum, which sizes the scratch buffers.
    /// </summary>
    public IReadOnlyList<int>? LayerNumHeads { get; init; }

    /// <summary>
    /// Per-Layer-Embedding (PLE) projection width. Gemma 4 E4B = 256. 0 when the
    /// model has no PLE table.
    /// </summary>
    public int PerLayerEmbeddingWidth { get; init; }

    /// <summary>Whether each layer has a post-attention RMSNorm before residual add (Gemma 4).</summary>
    public bool HasPostAttnNorm { get; init; }

    /// <summary>Whether each layer has a post-FFN RMSNorm before residual add (Gemma 4).</summary>
    public bool HasPostFfwNorm { get; init; }

    /// <summary>Whether the model carries a <c>per_layer_token_embd.weight</c> table (Gemma 4 PLE).</summary>
    public bool HasPerLayerTokenEmbd { get; init; }

    /// <summary>
    /// Whether each layer has a learned <c>layer_output_scale.weight</c> scalar applied
    /// to the layer output (Gemma 4).
    /// </summary>
    public bool HasLayerOutputScale { get; init; }

    /// <summary>
    /// Gemma 4 mixture-of-experts layers (26B-A4B): a dense FFN and a routed-expert FFN run side by side on the same post-attention residual and their
    /// separately normalised outputs are summed (fused <c>ffn_gate_up_exps</c>, router scale, per-expert down scale, <c>pre_ffw_norm_2</c>,
    /// <c>post_ffw_norm_1</c>/<c>_2</c>). CPU forward pass only.
    /// </summary>
    public bool ParallelDenseMoe { get; init; }

    /// <summary>
    /// FFN activation function. <see cref="FfnActivation.Silu"/> for the vast majority of
    /// architectures (LLaMA/Mistral/Qwen/etc); <see cref="FfnActivation.GeluApprox"/> for Gemma 4.
    /// </summary>
    public FfnActivation FfnActivation { get; init; } = FfnActivation.Silu;

    /// <summary>
    /// Per-layer xIELU parameters (Apertus). Non-null iff the model's FFN is non-gated with xIELU
    /// activation — detected at load time from tensor inventory (no <c>ffn_gate</c> weight) rather
    /// than from architecture string, matching the pattern <c>HasAttnBias</c> etc. use. All four
    /// arrays are always non-null together (Apertus always declares all four GGUF keys) or all
    /// null. See <c>SimdKernels.XieluInPlace</c> for the formula and the llama.cpp reference.
    /// </summary>
    public IReadOnlyList<float>? XieluAlphaN { get; init; }
    public IReadOnlyList<float>? XieluAlphaP { get; init; }
    public IReadOnlyList<float>? XieluBeta { get; init; }
    public IReadOnlyList<float>? XieluEps { get; init; }

    /// <summary>
    /// Whether the non-gated FFN (no <c>ffn_gate</c> tensor) uses ReLU-squared
    /// (<c>max(0,x)^2</c>, llama.cpp's <c>LLM_FFN_RELU_SQR</c>) instead of GELU. JAIS-2 is the
    /// only known user (confirmed against <c>src/models/jais2.cpp</c>: <c>build_ffn(..., NULL,
    /// ..., LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il)</c>, biased up/down like GPT-NeoX's GELU shape) —
    /// not detectable from tensor inventory alone, since a biased non-gated FFN looks identical on
    /// disk whether it means "GELU" or "ReLU-squared"; needs the arch-string check the same way
    /// <see cref="XieluAlphaN"/>'s absence-vs-GELU default already relies on <em>xielu.*</em>
    /// metadata presence rather than a tensor-shape signal.
    /// </summary>
    public bool UsesReluSquared { get; init; }

    /// <summary>
    /// Routed MoE experts use a gated ReLU, <c>gate = relu(gate) * up</c> (llama.cpp LLM_FFN_RELU with a gate; SmallThinker). The default is SiLU.
    /// </summary>
    public bool ExpertGatedRelu { get; init; }

    /// <summary>
    /// The MoE router reads the layer input before the attention norm (llama.cpp smallthinker.cpp: <c>probs = ffn_gate_inp · inpL</c>), not the
    /// normalised FFN input. The default is the normalised input.
    /// </summary>
    public bool MoeRouterFromLayerInput { get; init; }

    /// <summary>
    /// MoE expert groups from the GGUF (<c>{arch}.expert_group_count</c>) and how many groups each token keeps
    /// (<c>{arch}.expert_group_used_count</c>). Only used when <see cref="GroupLimitedMoeRouting"/> is set.
    /// </summary>
    public int ExpertGroupCount { get; init; }

    /// <inheritdoc cref="ExpertGroupCount"/>
    public int ExpertGroupUsedCount { get; init; }

    /// <summary>
    /// Group-limited top-k routing (DeepSeek-V3 style): each group is scored by the sum of its two best selection scores, the best
    /// <see cref="ExpertGroupUsedCount"/> groups are kept, and the top-k experts are chosen inside them. llama.cpp
    /// (<c>build_moe_ffn</c>) applies this whenever the GGUF has more than one group. The engine applies it only where a descriptor
    /// opts in (bailingmoe2); the other families that carry the key have not been checked against it.
    /// </summary>
    public bool GroupLimitedMoeRouting { get; init; }

    /// <summary>
    /// Per-layer flag: <c>true</c> when the layer uses sliding-window attention,
    /// <c>false</c> for global (full-context) attention. <c>null</c> when every
    /// layer is global. Gemma 4 follows a 5-SWA : 1-global repeating pattern.
    /// </summary>
    public IReadOnlyList<bool>? IsSwaLayer { get; init; }

    /// <summary>
    /// Per-layer KV-cache source. <c>-1</c> means the layer owns its own K/V;
    /// otherwise the layer aliases another layer's KV pages (Gemma 4
    /// <c>shared_kv_layers</c> tail). <c>null</c> when no layer shares KV.
    /// </summary>
    public IReadOnlyList<int>? KvSourceLayer { get; init; }

    /// <summary>
    /// Per-layer attention head dimension (Gemma 4 mixes 256 for SWA and 512 for
    /// global). <c>null</c> when every layer uses <see cref="HeadDim"/>.
    /// </summary>
    public IReadOnlyList<int>? LayerHeadDim { get; init; }

    /// <summary>
    /// Per-layer RoPE rotation dimension (Gemma 4 mixes 256 for SWA and 512 for
    /// global). <c>null</c> when every layer uses <see cref="RopeDim"/>.
    /// </summary>
    public IReadOnlyList<int>? LayerRopeDim { get; init; }

    /// <summary>
    /// When true, the forward pass rotates <see cref="LayerRopeDim"/>[layer] channels on each layer instead of the
    /// global <see cref="RopeDim"/> (Spark-X: llama.cpp n_rot(il), 64 on full-attention layers and 256 on SWA layers).
    /// Other families keep the global width.
    /// </summary>
    public bool RopeWidthPerLayer { get; init; }

    /// <summary>
    /// Per-layer KV head count. Gemma 4 12B (dense) mixes 8 (GQA) on SWA layers
    /// and 1 (MQA) on global layers; stored in the GGUF as a per-layer
    /// <c>attention.head_count_kv</c> array. <c>null</c> when every layer uses the
    /// scalar <see cref="NumKvHeads"/>.
    /// </summary>
    public IReadOnlyList<int>? LayerKvHeads { get; init; }

    /// <summary>
    /// When <c>true</c>, attention reuses the K projection as V on the layers that
    /// omit a <c>attn_v.weight</c> tensor (Gemma 4 12B global layers,
    /// <c>attention_k_eq_v=true</c> in the HF config). Such layers carry no V
    /// projection; the K output doubles as the value stream. <c>false</c> for the
    /// usual separate-K/V layout.
    /// </summary>
    public bool AttentionKEqV { get; init; }

    /// <summary>
    /// Extract hyperparameters from GGUF metadata using the model's architecture prefix.
    /// Supports llama-family models (llama, mistral, qwen, smollm, etc.) and MoE variants.
    /// </summary>
    /// <summary>
    /// Stage A of model-hyperparameter extraction: structural facts read from metadata and the tensor inventory.
    /// <paramref name="metadataArchitecture"/> is the key namespace to read (<c>{ns}.block_count</c>, ...); null means
    /// the file's own <c>general.architecture</c> (default <c>llama</c>). Architecture-specific interpretation is being
    /// moved out of here into <see cref="ModelArchitectureSemanticsContext"/> hooks owned by each architecture
    /// descriptor (docs/2-coverage/2026-10-08-architecture-semantics-admission-plan.md); rules not yet moved remain below.
    /// </summary>
    public static ModelHyperparams CreateBaseline(IReadOnlyDictionary<string, object> metadata,
        IModelTensorSource? tensorSource, string? metadataArchitecture, ModelArchitectureTraits? traits = null)
    {
        var arch = metadataArchitecture
            ?? (metadata.TryGetValue("general.architecture", out var a) ? (string)a : "llama");
        // Structural facts come from the resolved descriptor on the normal load path; the by-name table serves direct callers.
        traits ??= ModelArchitectureTraits.Legacy(arch);

        int numExperts = GetInt(metadata, $"{arch}.expert_count");
        int numActiveExperts = GetInt(metadata, $"{arch}.expert_used_count");
        bool isMoE = numExperts > 0;

        // Detect features by probing tensor names
        bool hasAttnBias = metadata.ContainsKey("_opentailllm.has_attn_bias")
            || (tensorSource?.FindTensor("blk.0.attn_q.bias") is not null)
            // GPT-NeoX/Pythia ships a fused blk.N.attn_qkv.bias rather than separate
            // attn_q/attn_k/attn_v biases — see ForwardPass's fused-QKV constructor path.
            || (tensorSource?.FindTensor("blk.0.attn_qkv.bias") is not null);
        // The output-projection bias is optional even when Q/K/V bias is present (Qwen2 omits it).
        bool hasAttnOutputBias = hasAttnBias
            && (metadata.ContainsKey("_opentailllm.has_attn_output_bias")
                || (tensorSource?.FindTensor("blk.0.attn_output.bias") is not null));
        bool hasNormBias = metadata.ContainsKey("_opentailllm.has_norm_bias")
            || (tensorSource?.FindTensor("blk.0.attn_norm.bias") is not null);
        bool hasFfnBias = metadata.ContainsKey("_opentailllm.has_ffn_bias")
            || (tensorSource?.FindTensor("blk.0.ffn_up.bias") is not null);
        // Probe the first layer that has one: hybrids (LFM2) can start with a conv layer that has no attention.
        string qNormProbe = "blk.0.attn_q_norm.weight";
        for (int pl = 0; pl < 16 && tensorSource is not null; pl++)
            if (tensorSource.FindTensor($"blk.{pl}.attn_q_norm.weight") is not null) { qNormProbe = $"blk.{pl}.attn_q_norm.weight"; break; }
        bool hasQkNorm = metadata.ContainsKey("_opentailllm.has_qk_norm")
            || (tensorSource?.FindTensor(qNormProbe) is not null);
        bool perChannelQkNorm = false;
        if (hasQkNorm && tensorSource is not null)
        {
            var qNormInfo = tensorSource.FindTensor(qNormProbe);
            int numHeadsTmp = GetInt(metadata, $"{arch}.attention.head_count");
            int embDimTmp = GetInt(metadata, $"{arch}.embedding_length");
            int headDimMetaTmp = GetInt(metadata, $"{arch}.attention.key_length");
            int headDimTmp = headDimMetaTmp > 0 ? headDimMetaTmp
                : (numHeadsTmp > 0 ? embDimTmp / numHeadsTmp : embDimTmp);
            if (qNormInfo is not null && headDimTmp > 0 && numHeadsTmp > 0)
                perChannelQkNorm = qNormInfo.Value.ElementCount >= (long)numHeadsTmp * headDimTmp;
        }
        bool hasSharedExpert = isMoE
            && (GetInt(metadata, $"{arch}.expert_shared_count") > 0
                || (tensorSource?.FindTensor("blk.0.ffn_gate_shexp.weight") is not null)
                || (tensorSource?.FindTensor("blk.1.ffn_gate_shexp.weight") is not null));
        int sharedExpertDim = 0;
        if (hasSharedExpert)
            foreach (var l in new[] { 0, 1, GetInt(metadata, $"{arch}.leading_dense_block_count", 0) })
            {
                // Gated shared expert: the gate tensor's output width. Non-gated (Nemotron-3.5 ReLU²) has no gate tensor, so the
                // up projection's output width is the same n_shared x expert dim (llama.cpp: expert_shared_feed_forward_length).
                var shx = tensorSource?.FindTensor($"blk.{l}.ffn_gate_shexp.weight") ?? tensorSource?.FindTensor($"blk.{l}.ffn_up_shexp.weight");
                if (shx is not null)
                {
                    sharedExpertDim = (int)shx.Value.Dimensions[1];
                    break;
                }
            }

        // Routed-expert width. Newer GGUFs carry expert_feed_forward_length; older converts (Qwen1.5-MoE-A2.7B, qwen2moe) do not,
        // and feed_forward_length is then the DENSE width (5632 there), not the experts' (1408). The stacked expert tensor
        // [embDim, expertFfn, nExperts] has the real width, so read it from there, as llama.cpp does for the missing key.
        int expertFfnFromTensor = 0;
        if (isMoE && GetInt(metadata, $"{arch}.expert_feed_forward_length") <= 0)
            foreach (var l in new[] { 0, 1, GetInt(metadata, $"{arch}.leading_dense_block_count", 0) })
                if (tensorSource?.FindTensor($"blk.{l}.ffn_gate_exps.weight") is { Dimensions.Length: 3 } gx)
                {
                    expertFfnFromTensor = (int)gx.Dimensions[1];
                    break;
                }

        // NoPE: every Nth layer skips RoPE entirely. Hardcoded in llama.cpp rather than stored in
        // GGUF metadata, for both architectures that use it — Llama-4 (`llama.cpp` sets
        // n_no_rope_layer_step = 4); SmolLM3 (`models/smollm3.cpp` does the same) now lives in its descriptor's ApplyModelSemantics. The gate
        // below, `(layer + 1) % step != 0`, is the same expression llama.cpp applies.
        int noRopeStep = 0;
        // Granite hybrids use rope.scaling.finetuned as a RoPE on/off switch, default on (llama.cpp
        // granite-hybrid.cpp load_arch_hparams). Granite 4.0-H ships false: NoPE on every attention layer.
        // RoPE convention: NEOX (pairs offset by headDim/2) vs NORM/interleaved (consecutive pairs).
        // Mirrors llama.cpp's llama_model_rope_type() in src/llama-model.cpp (NEOX block).
        // Architectures NOT listed here default to NORM (LLaMA-style interleaved).
        // Special rope types (MROPE for PADDLEOCR, IMROPE for QWEN3VL family, conditional
        // for GLM4/GLM4_MOE) are not currently supported and would need their own dispatch.
        // qwen2vl IS listed below as NEOX, but ONLY for text-only use (no image/video tokens ever
        // fed through this engine's forward pass) -- confirmed against the real vendored
        // `transformers.models.qwen2_vl.modeling_qwen2_vl` source (2026-09-18, docs/089): for pure
        // text, `get_rope_index`'s own docstring states "text tokens use standard 1D RoPE" (all 3
        // M-RoPE position axes t/h/w are set to the SAME sequential value for text tokens), and
        // `rotate_half` uses the standard NEOX (rotate-half, not interleaved) convention. Feeding
        // the same position value into all 3 mrope_section channel groups is mathematically
        // identical to plain single-axis 1D NEOX rope -- the multimodal section-splitting only
        // matters when real image/video tokens are interleaved with text, which this engine's
        // text-conditioning-extraction use case (docs/089, Qwen Image's Mistral-equivalent path)
        // never does.
        // NEOX (rotate-half) vs NORM (interleaved) RoPE pairing, mirroring llama.cpp llama_model_rope_type().
        // Registered architectures declare this on their ArchitectureDescriptor (UsesNeoxRope); this table only covers
        // GGUF architectures that have no descriptor (BERT-family embedding models, Dream, ...).
        bool isNeoxRope = arch switch
        {
            "falcon-h1" or "grok" or "dbrx" or "bert" or "jina-bert-v3" or "modern-bert" or "nomic-bert" or "nomic-bert-moe" or "eurobert" or "qwen3vlmoe" or "dream" or "qwen3-tts" or "llada-moe" or "rnd1" or "plamo" or "plamo2" or "gemma-embedding" or "openelm" or "nemotron" or "exaone-moe" or "dots1" or "grovemoe" or "minimax-m2" or "cogvlm" or "pangu-embedded" or "qwen3next" or "step35" => true,
            _ => false,
        };
        // Real, per-checkpoint override: some checkpoints declaring a standard architecture
        // string (e.g. "qwen3") are actually fine-tuned variants requiring the OTHER real RoPE
        // pairing convention -- confirmed real for at least one checkpoint (Qwen3 Forced
        // Aligner's text decoder, whose own config.json declares `rope_scaling.interleaved=true`/
        // `mrope_interleaved=true`, a real Qwen2-VL/Qwen2.5-Omni-family M-RoPE variant this
        // engine does not otherwise support -- but whose real position ids are plain 1D
        // sequential for text-only use, per the reference's own `qwen_position_ids`, so the only
        // numerically meaningful difference from standard NEOX rotation is the interleaved
        // (adjacent-pair) pairing convention itself, not any 3D section-splitting). A bridging
        // `IModelTensorSource` can set `"{arch}.rope.is_neox"` in its metadata to force this
        // per-checkpoint rather than per-architecture, without affecting any other checkpoint
        // that legitimately declares the same architecture string.
        if (metadata.TryGetValue($"{arch}.rope.is_neox", out var neoxOverride) && neoxOverride is bool neoxOverrideValue)
            isNeoxRope = neoxOverrideValue;

        int embDim = GetInt(metadata, $"{arch}.embedding_length");
        int numHeads = GetInt(metadata, $"{arch}.attention.head_count");
        // Some models (e.g. Qwen3-MoE) use a head dim that differs from embDim/numHeads.
        // Read from metadata if available; fall back to computed value.
        int headDimFromMeta = GetInt(metadata, $"{arch}.attention.key_length_mla", 0) is > 0 and var kMla
            ? kMla : GetInt(metadata, $"{arch}.attention.key_length");
        if (headDimFromMeta == 0 && traits.HeadDimFromWkvHeadSize)
            headDimFromMeta = GetInt(metadata, $"{arch}.wkv.head_size");
        int headDim = headDimFromMeta > 0 ? headDimFromMeta : (numHeads > 0 ? embDim / numHeads : embDim);

        // Partial RoPE: rope.dimension_count, when present and smaller than headDim,
        // rotates only the first ropeDim dims of each head. qwen35moe rotates 64 of 256.
        int ropeDimFromMeta = GetInt(metadata, $"{arch}.rope.dimension_count");
        int ropeDim = ropeDimFromMeta > 0 ? ropeDimFromMeta : headDim;

        // Hybrid Gated-DeltaNet detection. qwen35moe (and similar future architectures)
        // interleave recurrent and attention blocks. We rely on metadata exclusively here;
        // the synthetic-metadata probe in GgufModel.Open injects _opentailllm.is_hybrid_ssm
        // when GDN tensors are observed.
        bool isHybridSsm = metadata.ContainsKey("_opentailllm.is_hybrid_ssm")
                        || traits.Hybrid == HybridKind.GatedDeltaNet;
        // Mamba-2 hybrids also carry ssm.* tensors (so the probe above fires) but are a different recurrence:
        // selective scan, not delta rule. A layer is recurrent iff its head_count_kv entry is 0 (llama.cpp
        // granite-hybrid.cpp / nemotron-h.cpp is_recr_impl).
        bool isMamba2Hybrid = traits.Hybrid == HybridKind.Mamba2;
        // Falcon-H1: attention and a Mamba-2 mixer in every layer, summed (see Mamba2ParallelWithAttention).
        bool isMamba2Parallel = traits.Hybrid == HybridKind.Mamba2Parallel;
        // Liquid LFM2: gated short-conv layers (head_count_kv 0) + attention layers (llama.cpp lfm2.cpp).
        bool isShortConvHybrid = traits.Hybrid == HybridKind.ShortConv;
        // Jamba: its Mamba-1 layers carry ssm.* tensors too (the probe fires), but run in the dense pass, not the GDN hybrid pass.
        bool isMamba1Hybrid = traits.Hybrid == HybridKind.Mamba1;
        if (isMamba2Hybrid || isMamba2Parallel || isShortConvHybrid || isMamba1Hybrid) isHybridSsm = false;

        // {arch}.block_count is the total block count in the file, which on MTP-enabled
        // models (qwen35 27B-MTP, qwen35moe-MTP) includes the MTP head blocks appended
        // after the main layers. Strip them so NumLayers reflects only the main model;
        // MTP blocks are loaded separately by the MTP head logic.
        int totalBlocks = GetInt(metadata, $"{arch}.block_count");
        int numMtpLayers = GetInt(metadata, $"{arch}.nextn_predict_layers", 0);
        int numLayers = totalBlocks - numMtpLayers;

        IReadOnlyList<LayerType>? layerTypes = null;
        GdnConfig? gdn = null;
        Mamba2Config? mamba2 = null;
        IReadOnlyList<bool>? isMamba2Layer = null;
        bool mamba2ParallelWithAttention = false;
        IReadOnlyList<bool>? hybridFfnOnlyLayer = null;
        IReadOnlyList<bool>? hybridNoFfnLayer = null;
        int mamba2KvHeads = 0;
        int mamba2MaxFf = 0;
        IReadOnlyList<bool>? isShortConvLayer = null;
        if (isShortConvHybrid && numLayers > 0)
        {
            var kvArr = GetIntArray(metadata, $"{arch}.attention.head_count_kv");
            var sc = new bool[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                int kv = kvArr is { Count: > 0 } ? kvArr[i % kvArr.Count] : GetInt(metadata, $"{arch}.attention.head_count_kv");
                sc[i] = kv == 0;
                mamba2KvHeads = Math.Max(mamba2KvHeads, kv);
            }
            isShortConvLayer = sc;
        }
        // Mamba-1 layers (Jamba): recurrent where head_count_kv is 0; the config comes from the ssm.* keys.
        IReadOnlyList<bool>? isMamba1Layer = null;
        if (traits.Hybrid == HybridKind.Mamba1 && numLayers > 0)
        {
            var kvArr = GetIntArray(metadata, $"{arch}.attention.head_count_kv");
            var m1 = new bool[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                int kv = kvArr is { Count: > 0 } ? kvArr[i % kvArr.Count] : GetInt(metadata, $"{arch}.attention.head_count_kv");
                m1[i] = kv == 0;
                mamba2KvHeads = Math.Max(mamba2KvHeads, kv);   // the attention layers' KV head count (Jamba: 1)
            }
            isMamba1Layer = m1;
        }

        // Kimi Delta Attention layers (bailingmoe3): recurrent where head_count_kv is 0, attention (MLA) elsewhere.
        IReadOnlyList<bool>? isKdaLayer = null;
        if (GetInt(metadata, $"{arch}.kda.head_dim", 0) > 0 && numLayers > 0)
        {
            var kvArr = GetIntArray(metadata, $"{arch}.attention.head_count_kv");
            var kda = new bool[numLayers];
            for (int i = 0; i < numLayers; i++)
                kda[i] = (kvArr is { Count: > 0 } ? kvArr[i % kvArr.Count] : GetInt(metadata, $"{arch}.attention.head_count_kv")) == 0;
            isKdaLayer = kda;
        }
        if ((isMamba2Hybrid || isMamba2Parallel) && numLayers > 0)
        {
            var kvArr = GetIntArray(metadata, $"{arch}.attention.head_count_kv");
            var ffArr = GetIntArray(metadata, $"{arch}.feed_forward_length");
            // Nemotron-H layers carry exactly ONE sublayer each (llama.cpp nemotron-h.cpp): Mamba-2 (kv 0, ff 0),
            // attention (kv > 0, ff 0) or MLP only (kv 0, ff > 0), each with its own attn_norm and residual.
            // Granite-H layers are Mamba-2 or attention, always followed by the FFN.
            bool singleSublayer = traits.SingleSublayerBlocks;
            var recurrent = new bool[numLayers];
            var ffnOnly = new bool[numLayers];
            var noFfn = new bool[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                int kv = kvArr is { Count: > 0 } ? kvArr[i % kvArr.Count] : GetInt(metadata, $"{arch}.attention.head_count_kv");
                int ff = ffArr is { Count: > 0 } ? ffArr[i % ffArr.Count] : GetInt(metadata, $"{arch}.feed_forward_length");
                recurrent[i] = kv == 0 && (!singleSublayer || ff == 0);
                ffnOnly[i] = singleSublayer && kv == 0 && ff > 0;
                noFfn[i] = singleSublayer && !ffnOnly[i];
                mamba2KvHeads = Math.Max(mamba2KvHeads, kv);
                mamba2MaxFf = Math.Max(mamba2MaxFf, ff);
            }
            // Falcon-H1 layers all keep attention, so no layer replaces it; the mixer runs beside it (Mamba2ParallelWithAttention).
            isMamba2Layer = isMamba2Parallel ? null : recurrent;
            mamba2ParallelWithAttention = isMamba2Parallel;
            if (singleSublayer)
            {
                hybridFfnOnlyLayer = ffnOnly;
                hybridNoFfnLayer = noFfn;
            }
            mamba2 = new Mamba2Config(
                ConvKernel: GetInt(metadata, $"{arch}.ssm.conv_kernel"),
                InnerSize:  GetInt(metadata, $"{arch}.ssm.inner_size"),
                StateSize:  GetInt(metadata, $"{arch}.ssm.state_size"),
                NumHeads:   GetInt(metadata, $"{arch}.ssm.time_step_rank"),
                NumGroups:  Math.Max(1, GetInt(metadata, $"{arch}.ssm.group_count")));
        }
        if (isHybridSsm && numLayers > 0)
        {
            int fullAttnInterval = GetInt(metadata, $"{arch}.full_attention_interval", 4);
            var types = new LayerType[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                // qwen35moe: full attention when (i+1) % full_attention_interval == 0.
                // i.e. the LAST layer of each group of full_attention_interval is full attn.
                bool isFullAttn = fullAttnInterval > 0 && ((i + 1) % fullAttnInterval) == 0;
                types[i] = isFullAttn ? LayerType.Attention : LayerType.GatedDeltaNet;
            }
            layerTypes = types;

            gdn = new GdnConfig(
                NumKHeads:    GetInt(metadata, $"{arch}.ssm.group_count"),
                NumVHeads:    GetInt(metadata, $"{arch}.ssm.time_step_rank"),
                HeadDim:      GetInt(metadata, $"{arch}.ssm.state_size"),
                InnerSize:    GetInt(metadata, $"{arch}.ssm.inner_size"),
                ConvKernel:   GetInt(metadata, $"{arch}.ssm.conv_kernel"),
                FullAttentionInterval: fullAttnInterval);
        }


        int slidingWindow = 0;
        int perLayerEmbedWidth = 0;
        float finalLogitSoftcap = 0f;
        float ropeThetaSwa = 0f;
        float embeddingScale = 1f;
        float residualScale = 1f;
        float attentionScaleOverride = 0f;
        float alibiMaxBias = GetFloat(metadata, $"{arch}.attention.max_alibi_bias");
        // The QKV clamp value (attention.clamp_kqv). Read generically; only an architecture descriptor acts on it (MPT refuses a positive
        // value, since the clamp is not implemented). Nothing else reads it, so the other architectures that carry the key are unchanged.
        float clampKqv = GetFloat(metadata, $"{arch}.attention.clamp_kqv");
        float logitScale = 1f;
        bool hasPerLayerTokenEmbd = false;
        bool hasLayerOutputScale = false;
        FfnActivation ffnActivation = FfnActivation.Silu;
        IReadOnlyList<bool>? isSwaLayer = null;
        IReadOnlyList<int>? kvSourceLayer = null;
        IReadOnlyList<int>? layerHeadDim = null;
        IReadOnlyList<int>? layerRopeDim = null;
        IReadOnlyList<int>? layerKvHeads = null;
        bool attentionKEqV = false;

        // Post-sublayer norm (weight applied to the sublayer's OUTPUT, immediately before the
        // residual add) — tensor-presence detected generically rather than gated to any one
        // architecture. Gemma 4 combines this with an ordinary pre-norm (sandwich norm). OLMo2
        // has NO pre-norm tensor at all (attn_norm/ffn_norm are absent from its GGUF) and uses
        // ONLY this post-norm, reusing the exact same llama.cpp tensor names/roles
        // (LLM_TENSOR_ATTN_POST_NORM/FFN_POST_NORM both map to blk.%d.post_attention_norm /
        // blk.%d.post_ffw_norm for both architectures) — see src/models/olmo2.cpp vs gemma4.cpp.
        // GLM-4.5 (glm4moe) names its pre-FFN norm post_attention_norm (llama.cpp glm4-moe.cpp: norm(ffn_inp) then
        // the FFN), so there it is the FFN norm, NOT a Gemma/OLMo2-style norm on the attention output.
        bool hasPostAttnNorm = (metadata.ContainsKey("_opentailllm.has_post_attn_norm")
            || (tensorSource?.FindTensor("blk.0.post_attention_norm.weight") is not null));
        bool hasPostFfwNorm = metadata.ContainsKey("_opentailllm.has_post_ffw_norm")
            || (tensorSource?.FindTensor("blk.0.post_ffw_norm.weight") is not null);

        // DeepSeek2 (MLA) YaRN attention-score correction (src/models/deepseek2.cpp): YaRN's
        // own magnitude scaling (baked into the RoPE cos/sin table itself, see the YaRN table
        // builder ForwardPass.cs constructs) uses the ambient attn_factor. This is a SEPARATE,
        // architecture-specific second correction applied only to the attention softmax scale
        // (kq_scale):
        //   attn_factor_org = attn_factor * (1 + 0.1*log(factor))
        //   mscale = attn_factor_org * (1 + 0.1*RopeYarnLogMul*log(factor))
        //   kq_scale = mscale^2 / sqrt(n_embd_head_k_mla)
        // where factor = RopeYarnFactor and "attn_factor" is NOT a constant 1 -- it's
        // llama-context.cpp's cparams.yarn_attn_factor, which that file deliberately PRE-DIVIDES
        // by (1 + 0.1*log(factor)) ("cancel this factor" -- discussions/7416, PR #17945)
        // specifically so deepseek2.cpp's attn_factor_org multiplication cancels it back out.
        // The pre-division and re-multiplication always cancel exactly, so attn_factor_org
        // reduces to the PRE-cancellation value: 1 when RopeYarnLogMul != 0 (llama-context.cpp's
        // DEEPSEEK2 special case forces get_mscale(factor,mscale)/get_mscale(factor,mscale)'s
        // ratio to 1 regardless of the value), else get_mscale(factor, 1) = 1 + 0.1*log(factor).
        // With RopeYarnFactor==1 (no YaRN) this all collapses to the ordinary 1/sqrt(HeadDim)
        // every other architecture gets from AttentionScaleOverride's 0 sentinel -- so it's safe
        // to compute unconditionally for any KvLoraRank>0 (MLA) model, not just YaRN ones.
        bool isMla = GetInt(metadata, $"{arch}.attention.kv_lora_rank", 0) > 0;
        if (isMla && headDim > 0)
        {
            float freqScale = GetFloat(metadata, $"{arch}.rope.scaling.factor", 1f) is var yf && yf > 0f ? 1f / yf : 1f;
            float factor = 1f / freqScale;
            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX] llama.cpp's load_arch_hparams divides the raw
            // GGUF value by 0.1f right after reading it ("cancel the factor from the convert
            // script") -- every downstream consumer (this formula and llama-context.cpp's
            // ambient yarn_attn_factor) uses that ADJUSTED value, not the raw metadata one.
            float logMul = GetFloat(metadata, $"{arch}.rope.scaling.yarn_log_multiplier", 0f) / 0.1f;
            float attnFactorOrg = logMul != 0f ? 1f : (factor <= 1f ? 1f : 0.1f * MathF.Log(factor) + 1f);
            float mscale = attnFactorOrg * (1f + 0.1f * logMul * MathF.Log(factor));
            attentionScaleOverride = mscale * mscale / MathF.Sqrt(headDim);
        }
        // jais.cpp: kq_scale = 1/n_embd_head (not 1/sqrt).

        // xIELU non-gated FFN (Apertus): detected from tensor inventory (no ffn_gate weight),
        // same style as HasAttnBias/HasQkNorm — not gated on architecture string, since the
        // xielu.* GGUF keys are declared without an {arch}. prefix in llama.cpp's own key table
        // (llama-arch.cpp: "xielu.alpha_n" etc, unlike almost every other hparam key).
        IReadOnlyList<float>? xieluAlphaN = null, xieluAlphaP = null, xieluBeta = null, xieluEps = null;
        bool hasFfnGate = tensorSource?.FindTensor("blk.0.ffn_gate.weight") is not null;
        if (!hasFfnGate && numLayers > 0 && metadata.ContainsKey("xielu.alpha_n"))
        {
            var rawAlphaN = GetFloatArray(metadata, "xielu.alpha_n", numLayers)!;
            var rawAlphaP = GetFloatArray(metadata, "xielu.alpha_p", numLayers)!;
            xieluBeta = GetFloatArray(metadata, "xielu.beta", numLayers);
            xieluEps  = GetFloatArray(metadata, "xielu.eps", numLayers);

            // GGUF stores the RAW (pre-softplus) parameters — the reparametrization that keeps
            // them positive during training. ggml's actual compute kernel (op_xielu) takes them
            // already-transformed; the transform lives one layer up, in the ggml_xielu() graph
            // wrapper (ggml.c), NOT in load_arch_hparams or the kernel itself — easy to miss by
            // reading only the kernel, which is exactly how this was first gotten wrong (produced
            // fluent-looking garbage, not an error, on the first attempt at this receipt).
            // softplus(x) = x>20 ? x : log(1+exp(x)); effective_alpha_n = beta + softplus(raw_n),
            // effective_alpha_p = softplus(raw_p).
            static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
            var alphaN = new float[numLayers];
            var alphaP = new float[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                float beta = xieluBeta is { } b ? b[i] : 0f;
                alphaN[i] = beta + Softplus(rawAlphaN[i]);
                alphaP[i] = Softplus(rawAlphaP[i]);
            }
            xieluAlphaN = alphaN;
            xieluAlphaP = alphaP;
        }

        if (xieluAlphaN is not null && hasFfnBias)
        {
            // Both are non-gated FFN activations, but wire to mutually exclusive tensor sets
            // (xIELU: unbiased up/down + xielu.* params; GPT-NeoX GELU: biased up/down, no
            // xielu.* params). A GGUF advertising both would mean the tensor inventory doesn't
            // match either known non-gated architecture — refuse rather than guess.
            throw new NotSupportedException(
                "A non-gated FFN cannot be both xIELU and biased-GELU; refusing an ambiguous tensor layout.");
        }

        // GPT-NeoX/Pythia parallel-residual flag (llama.cpp LLM_KV_USE_PARALLEL_RESIDUAL).
        // The converter always writes this key for gptneox (defaulting the HF config's own
        // absence to true), so the GetBool fallback below only matters for a hand-edited GGUF.
        // Falcon has no such metadata key at all — its graph (src/models/falcon.cpp) hardcodes
        // the same 3-way residual sum unconditionally, so it's hardcoded here to match rather
        // than read from a key that was never written.
        //
        // StableLM is the opposite trap: its GGUF carries a `stablelm.use_parallel_residual` key
        // (the converter copies it straight from the HF config), but src/models/stablelm.cpp's
        // graph builder never reads that hparam at all — it branches on whether the per-layer
        // `ffn_norm` TENSOR exists (`if (layer.ffn_norm) sequential; else cur = inpSA` — reuse the
        // attn-norm output as the FFN input). StableLM-2-1.6B ships `use_parallel_residual: true`
        // in metadata while every layer still carries a real `ffn_norm` weight+bias, so trusting
        // the metadata key here would wrongly take the parallel path; only the 12B variant (no
        // `ffn_norm` tensor) is genuinely parallel-residual.
        bool useParallelResidual = GetBool(metadata, $"{arch}.use_parallel_residual");

        // Command-R (cohere2) uses true LayerNorm (build_norm's LLM_NORM, not LLM_NORM_RMS) but
        // ships no bias tensor at all — hasNormBias (tensor-presence) stays false, so this needs
        // an explicit arch-string check the same way useParallelResidual does above; a GGUF's
        // tensor inventory alone can't distinguish "RMSNorm with a weight tensor" from
        // "bias-less LayerNorm with a weight tensor", since both look identical on disk.
        // phimoe is the opposite case: it ships norm bias tensors but is RMSNorm + bias
        // (phi3.cpp's graph, shared by phimoe: build_norm(..., norm_b, LLM_NORM_RMS)).
        bool usesLayerNorm = hasNormBias;

        // OLMo v1 ships no attn_norm/ffn_norm/output_norm tensor at all (confirmed against
        // src/models/olmo.cpp: build_norm's weight AND bias arguments are both NULL) — the SAME
        // tensor-absence signal OLMo2 uses for "no pre-norm, sandwich-normed instead", so this
        // needs its own arch-string check to mean "normalize anyway, just with no parameters" as
        // opposed to OLMo2's "skip normalizing here entirely".

        return new ModelHyperparams
        {
            VocabSize = GetInt(metadata, $"{arch}.vocab_size"),
            ContextLength = GetInt(metadata, $"{arch}.context_length"),
            EmbeddingDim = embDim,
            NumLayers = numLayers,
            NumMtpLayers = numMtpLayers,
            NumHeads = numHeads,
            // Absorbed-MLA GGUFs (key_length_mla present) declare head_count_kv = 1 (the shared latent);
            // this engine expands K/V per head, so they need one KV head per query head.
            NumKvHeads = GetInt(metadata, $"{arch}.attention.key_length_mla", 0) > 0
                         && GetInt(metadata, $"{arch}.attention.kv_lora_rank", 0) > 0
                ? numHeads
                : mamba2KvHeads > 0 ? mamba2KvHeads
                : GetInt(metadata, $"{arch}.attention.head_count_kv",
                            GetInt(metadata, $"{arch}.attention.head_count")),
            // Per-layer feed_forward_length arrays (Nemotron-H: 0 on non-MLP layers) collapse to their max.
            IntermediateDim = mamba2MaxFf > 0 ? mamba2MaxFf : GetInt(metadata, $"{arch}.feed_forward_length"),
            HeadDim = headDim,
            // GPT-NeoX stores LayerNorm epsilon under attention.layer_norm_epsilon (the LayerNorm
            // key), not attention.layer_norm_rms_epsilon (the RMSNorm key other architectures use)
            // — the first GetFloat returns its 0f default and falls through for gptneox.
            RmsNormEps = GetFloat(metadata, $"{arch}.attention.layer_norm_rms_epsilon",
                GetFloat(metadata, $"{arch}.attention.layer_norm_epsilon", 1e-5f)),
            RopeTheta = GetFloat(metadata, $"{arch}.rope.freq_base", 10_000f),
            HasAttnBias = hasAttnBias,
            HasAttnOutputBias = hasAttnOutputBias,
            HasNormBias = hasNormBias,
            UsesLayerNorm = usesLayerNorm,
            HasFfnBias = hasFfnBias,
            UseParallelResidual = useParallelResidual,
            HasQkNorm = hasQkNorm,
            IsPerChannelQkNorm = perChannelQkNorm,
            IsMoE = isMoE,
            NumExperts = numExperts,
            NumActiveExperts = numActiveExperts,
            ExpertIntermediateDim = GetInt(metadata, $"{arch}.expert_feed_forward_length",
                                       expertFfnFromTensor > 0 ? expertFfnFromTensor : GetInt(metadata, $"{arch}.feed_forward_length")),
            HasSharedExpert = hasSharedExpert,
            SharedExpertIntermediateDim = sharedExpertDim,
            NumSharedExperts = GetInt(metadata, $"{arch}.expert_shared_count", hasSharedExpert ? 1 : 0),
            LeadingDenseBlockCount = GetInt(metadata, $"{arch}.leading_dense_block_count", 0),
            KvLoraRank = GetInt(metadata, $"{arch}.attention.kv_lora_rank", 0),
            QLoraRank = GetInt(metadata, $"{arch}.attention.q_lora_rank", 0),
            // glm4moe defaults to sigmoid + selection bias when the key is absent (llama.cpp glm4-moe.cpp).
            ExpertGatingFunc = GetInt(metadata, $"{arch}.expert_gating_func", traits.DefaultExpertGatingFunc),
            // Absorbed-MLA GGUFs (split attn_k_b / attn_v_b) store the latent sizes in
            // key_length / value_length (576 / 512) and the per-head sizes in *_mla (192 / 128).
            MlaVHeadDim = GetInt(metadata, $"{arch}.attention.value_length_mla", 0) is > 0 and var vMla
                ? vMla : GetInt(metadata, $"{arch}.attention.value_length", 0),
            RopeYarnFactor = GetFloat(metadata, $"{arch}.rope.scaling.factor", 1f),
            RopeYarnOrigCtxLen = GetInt(metadata, $"{arch}.rope.scaling.original_context_length", 0),
            RopeScalingYarn = string.Equals(GetString(metadata, $"{arch}.rope.scaling.type"), "yarn", StringComparison.Ordinal),
            RopeYarnBetaFast = GetFloat(metadata, $"{arch}.rope.scaling.yarn_beta_fast", 32f),
            RopeYarnBetaSlow = GetFloat(metadata, $"{arch}.rope.scaling.yarn_beta_slow", 1f),
            RopeAttnFactor = GetFloat(metadata, $"{arch}.rope.scaling.attn_factor", 1f),
            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX] see the matching comment above -- same /0.1f
            // correction llama.cpp applies at load time, not just in the local kq_scale calc.
            RopeYarnLogMul = GetFloat(metadata, $"{arch}.rope.scaling.yarn_log_multiplier", 0f) / 0.1f,
            // llama.cpp's per-architecture MoE loaders diverge on where this comes from:
            // qwen3moe.cpp and olmoe.cpp pass a LITERAL true/false to build_moe_ffn (never
            // read any GGUF key), while every other MoE arch that supports it (deepseek2,
            // bailingmoe, glm4-moe, cohere2moe, dots1, minimax-m3, nemotron-h, step35, ...)
            // calls ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM, hparams.expert_weights_norm, false)
            // -- an explicit FALSE default (see llama-hparams.h's own field default), not true.
            // Ground-truth-verified 2026-08-21 via llama-eval-callback against
            // DeepSeek-V2-Lite-Chat: the real graph has NO renormalization node between the
            // top-k softmax probs and the weighted expert combine, confirming false is correct
            // for this checkpoint (its GGUF has no expert_weights_norm key at all). The
            // previous version of this line defaulted to TRUE for every non-olmoe architecture
            // (including deepseek2) when the key was absent -- backwards from llama.cpp's own
            // default, and the reason this fix didn't unblock deepseek2 on first attempt.
            // llama (Mixtral-style experts): llama.cpp's llama.cpp builder passes norm_w = true (a dense llama has no router, so it is moot there).
            // phimoe: phi3.cpp's build_moe_ffn passes norm_w = true unconditionally; so do granite.cpp
            // (granitemoe) and granite-hybrid.cpp (Granite 4.0-H tiny/small MoE; without it the small
            // model's wikitext PPL was 157 vs llama.cpp 9.41, 2026-09-28).
            // hunyuan-moe: from memory of src/models/hunyuan-moe.cpp (norm_w = true, softmax gating); Stage A against llama-server confirms or refutes it.
            NormalizeMoeTopKWeights = traits.NormalizeMoeTopKWeightsByDefault ? true
                : GetBool(metadata, $"{arch}.expert_weights_norm", false),
            // llama.cpp's LLM_KV_EXPERT_WEIGHTS_SCALE ("routed_scaling_factor" in DeepSeek-V2/V3's
            // HF config) -- multiplies every routed expert's weight after top-k selection/
            // renormalization. 1 (no-op) when the GGUF doesn't declare it.
            ExpertWeightsScale = GetFloat(metadata, $"{arch}.expert_weights_scale", 1f),
            ExpertGroupCount = GetInt(metadata, $"{arch}.expert_group_count", 0),
            ExpertGroupUsedCount = GetInt(metadata, $"{arch}.expert_group_used_count", 0),
            NoRopeLayerStep = noRopeStep,
            IsNeoxRope = isNeoxRope,
            RopeDim = ropeDim,
            IsHybridSsm = isHybridSsm,
            RopeSections = traits.ReadsRopeDimensionSections ? GetIntArray(metadata, $"{arch}.rope.dimension_sections") : null,
            RopeSectionsInterleaved = traits.RopeSectionsInterleaved, // qwen3vl: descriptor hook (semantics); qwen3vlmoe has no descriptor yet
            LayerTypes = layerTypes,
            Gdn = gdn,
            EmbeddingScale = embeddingScale,
            // llama-graph.cpp build_inp_embd: raw embeddings are scaled unless the model has deepstack layers
            // (Granite 4.0 Vision's granite.deepstack_mapping), whose multimodal inputs arrive unscaled.
            // Qwen3-VL (qwen3vl.cpp) adds slice il+1 after layer il for il < n_deepstack_layers, which is the same as
            // adding slice k before layer k: the Granite mapping shape with mapping[k] = k for k in [1, n].
            DeepstackMapping = GetIntArray(metadata, $"{arch}.deepstack_mapping")
                ?? (traits.DeepstackFromLayerCount && GetInt(metadata, $"{arch}.n_deepstack_layers") is int nDs && nDs > 0
                    ? Enumerable.Range(0, numLayers).Select(l => l >= 1 && l <= nDs ? l : -1).ToArray()
                    : null),
            ResidualScale = residualScale,
            AttentionScaleOverride = attentionScaleOverride,
            AlibiMaxBias = alibiMaxBias,
            AttentionClampKqv = clampKqv,
            LogitScale = logitScale,
            XieluAlphaN = xieluAlphaN,
            XieluAlphaP = xieluAlphaP,
            XieluBeta = xieluBeta,
            XieluEps = xieluEps,
            FinalLogitSoftcap = finalLogitSoftcap,
            RopeThetaSwa = ropeThetaSwa,
            SlidingWindowSize = slidingWindow,
                        AttnTempFloor = 8192,
            AttnTempOffset = 1f,
            PerLayerEmbeddingWidth = perLayerEmbedWidth,
            HasPostAttnNorm = hasPostAttnNorm,
            HasPostFfwNorm = hasPostFfwNorm,
            HasPerLayerTokenEmbd = hasPerLayerTokenEmbd,
            HasLayerOutputScale = hasLayerOutputScale,
            FfnActivation = ffnActivation,
            IsSwaLayer = isSwaLayer,
            KvSourceLayer = kvSourceLayer,
            LayerHeadDim = layerHeadDim,
            LayerRopeDim = layerRopeDim,
            LayerKvHeads = layerKvHeads,
            AttentionKEqV = attentionKEqV,
            Mamba2 = mamba2,
            Mamba2ParallelWithAttention = mamba2ParallelWithAttention,
            IsMamba2Layer = isMamba2Layer,
            IsKdaLayer = isKdaLayer,
            KdaHeadDim = GetInt(metadata, $"{arch}.kda.head_dim", 0),
            KdaConvKernel = GetInt(metadata, $"{arch}.ssm.conv_kernel", 0),
            KdaGateLowerBound = GetFloat(metadata, $"{arch}.kda.gate_lower_bound", 0f),
            IsMamba1Layer = isMamba1Layer,
            Mamba1InnerSize = GetInt(metadata, $"{arch}.ssm.inner_size", 0),
            Mamba1StateSize = GetInt(metadata, $"{arch}.ssm.state_size", 0),
            Mamba1DtRank = GetInt(metadata, $"{arch}.ssm.time_step_rank", 0),
            Mamba1ConvKernel = GetInt(metadata, $"{arch}.ssm.conv_kernel", 0),
            HybridFfnOnlyLayer = hybridFfnOnlyLayer,
            IsShortConvLayer = isShortConvLayer,
            ShortConvKernel = isShortConvHybrid ? GetInt(metadata, $"{arch}.shortconv.l_cache") : 0,
            HybridNoFfnLayer = hybridNoFfnLayer,
        };
    }

    internal static int GetInt(IReadOnlyDictionary<string, object> m, string key, int fallback = 0)
    {
        if (!m.TryGetValue(key, out var v)) return fallback;
        // Some keys are stored per-layer as an array (e.g. Gemma 4 12B's
        // gemma4.attention.head_count_kv = [8,8,8,8,8,1,…]). A plain Convert.ToInt32
        // throws on an array; collapse to the first element so the scalar reader
        // doesn't crash. IList covers the reader's object[] plus any typed array
        // (int[]/long[]). Per-layer consumers use GetIntArray instead.
        if (v is System.Collections.IList list) return list.Count > 0 ? Convert.ToInt32(list[0]) : fallback;
        return Convert.ToInt32(v);
    }

    internal static float GetFloat(IReadOnlyDictionary<string, object> m, string key, float fallback = 0f) =>
        m.TryGetValue(key, out var v) ? Convert.ToSingle(v) : fallback;

    internal static bool GetBool(IReadOnlyDictionary<string, object> m, string key, bool fallback = false) =>
        m.TryGetValue(key, out var v) ? Convert.ToBoolean(v) : fallback;

    internal static string? GetString(IReadOnlyDictionary<string, object> m, string key) =>
        m.TryGetValue(key, out var v) ? v as string : null;

    /// <summary>
    /// Reads a per-layer integer array (e.g. Gemma 4's per-layer
    /// <c>attention.head_count_kv</c>). Returns <c>null</c> when the key is absent
    /// or stored as a scalar (the caller then falls back to the scalar field).
    /// </summary>
    internal static IReadOnlyList<int>? GetIntArray(IReadOnlyDictionary<string, object> m, string key)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case IReadOnlyList<int> rl: return rl;          // int[]/List<int> — zero-copy
            case System.Collections.IList list:             // object[] (the reader's form), long[], … — convert
            {
                var result = new int[list.Count];
                for (int i = 0; i < list.Count; i++)
                    result[i] = Convert.ToInt32(list[i]);
                return result;
            }
            default: return null;
        }
    }

    internal static IReadOnlyList<bool>? GetBoolArray(IReadOnlyDictionary<string, object> m, string key)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case bool[] ba: return ba;
            case IReadOnlyList<bool> rl: return rl;
            case object[] oa:
            {
                var result = new bool[oa.Length];
                for (int i = 0; i < oa.Length; i++)
                    result[i] = Convert.ToBoolean(oa[i]);
                return result;
            }
            default: return null;
        }
    }

    /// <summary>Per-layer float array (e.g. Apertus's <c>xielu.alpha_n</c>). Same shape as
    /// <see cref="GetIntArray"/>; also accepts a scalar (broadcast to every layer), since
    /// <c>get_key_or_arr</c> on the llama.cpp side accepts either.</summary>
    internal static IReadOnlyList<float>? GetFloatArray(IReadOnlyDictionary<string, object> m, string key, int numLayers)
    {
        if (!m.TryGetValue(key, out var v)) return null;
        switch (v)
        {
            case IReadOnlyList<float> rl: return rl;
            case System.Collections.IList list:
            {
                var result = new float[list.Count];
                for (int i = 0; i < list.Count; i++)
                    result[i] = Convert.ToSingle(list[i]);
                return result;
            }
            default:
            {
                float scalar = Convert.ToSingle(v);
                var result = new float[numLayers];
                Array.Fill(result, scalar);
                return result;
            }
        }
    }
}

public abstract class ModelLayer
{
    public string Name { get; init; } = string.Empty;
}

public sealed class AttentionLayer : ModelLayer { }
public sealed class FeedForwardLayer : ModelLayer { }
public sealed class EmbeddingLayer : ModelLayer { }
public sealed class NormLayer : ModelLayer { }
public sealed class OutputLayer : ModelLayer { }

/// <summary>
/// Block type for one trunk layer. Hybrid models (qwen35moe) interleave the two
/// types according to a fixed interval; pure transformer models are all-Attention.
/// </summary>
/// <summary>
/// Mamba-2 mixer hyperparameters (llama.cpp <c>build_mamba2_layer</c>): <c>ssm.conv_kernel</c>, <c>ssm.inner_size</c>
/// (d_inner), <c>ssm.state_size</c> (d_state), <c>ssm.time_step_rank</c> (number of SSM heads) and
/// <c>ssm.group_count</c> (B/C groups). Head dim = InnerSize / NumHeads.
/// </summary>
public sealed record Mamba2Config(int ConvKernel, int InnerSize, int StateSize, int NumHeads, int NumGroups)
{
    /// <summary>Channels through the causal conv: x plus B and C.</summary>
    public int ConvDim => InnerSize + 2 * NumGroups * StateSize;
    /// <summary>Width of ssm_in's output: z, xBC and dt.</summary>
    public int InProjDim => 2 * InnerSize + 2 * NumGroups * StateSize + NumHeads;
    public int HeadDim => InnerSize / NumHeads;
}

public enum LayerType
{
    Attention = 0,
    GatedDeltaNet = 1,
}

/// <summary>
/// FFN inner activation. Most LLaMA-family models use SiLU/Swish gating; Gemma 4 uses
/// the tanh-approximation of GELU on the gate projection.
/// </summary>
public enum FfnActivation
{
    Silu = 0,
    GeluApprox = 1,
}

/// <summary>
/// Hyperparameters for a Gated DeltaNet recurrent block (linear attention with
/// delta-rule rank-1 state update). Despite the GGUF prefix <c>ssm.*</c>, this
/// is NOT Mamba selective scan — there is no per-state-dim A vector and the
/// recurrent state is a per-head matrix.
/// </summary>
/// <param name="NumKHeads">Number of key heads (= <c>ssm.group_count</c>). Each K head is shared by
/// <c>NumVHeads / NumKHeads</c> value heads (GQA-style for the GDN block).</param>
/// <param name="NumVHeads">Number of value heads (= <c>ssm.time_step_rank</c>). The per-head decay
/// (alpha/A) and write rate (beta) are scalars indexed by v-head.</param>
/// <param name="HeadDim">Head dimension shared by Q, K, V, and the per-head matrix state
/// (= <c>ssm.state_size</c>). Each head's recurrent state is a <c>[HeadDim, HeadDim]</c> matrix.</param>
/// <param name="InnerSize">Total value channels = <c>NumVHeads * HeadDim</c> (= <c>ssm.inner_size</c>).</param>
/// <param name="ConvKernel">Depthwise causal conv1d kernel size, applied to the joint Q‖K‖V stream
/// (= <c>ssm.conv_kernel</c>; typically 4).</param>
/// <param name="FullAttentionInterval">Stride between full-attention layers. With value 4,
/// layers where <c>(i+1) % 4 == 0</c> are full attention and the rest are GDN.</param>
public sealed record GdnConfig(
    int NumKHeads,
    int NumVHeads,
    int HeadDim,
    int InnerSize,
    int ConvKernel,
    int FullAttentionInterval)
{
    /// <summary>Total key channels = <c>NumKHeads * HeadDim</c>.</summary>
    public int KeyDim => NumKHeads * HeadDim;

    /// <summary>Total value channels = <c>NumVHeads * HeadDim</c>; equals <see cref="InnerSize"/>.</summary>
    public int ValueDim => NumVHeads * HeadDim;

    /// <summary>
    /// Channels in the joint QKV stream that the depthwise conv1d operates on:
    /// <c>KeyDim*2 + ValueDim</c> (Q and K share KeyDim each, V is ValueDim).
    /// </summary>
    public int ConvChannels => KeyDim * 2 + ValueDim;
}
