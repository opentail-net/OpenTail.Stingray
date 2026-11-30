using Vortice.Vulkan;
using static Vortice.Vulkan.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// GPU-accelerated forward pass for LLaMA-family transformers.
/// All weight data resides in VRAM. Compute shaders handle dequantization,
/// MatVec, normalization, attention, and FFN on the GPU.
///
/// For operations not yet GPU-accelerated (attention scoring/aggregation),
/// falls back to CPU with download/upload round-trips.
/// </summary>
public sealed unsafe partial class GpuForwardPass : IForwardPass
{
    private readonly EngineSettings _settings;
    private readonly VulkanBackend _gpu;
    private readonly GgufModel _model;
    private readonly ModelHyperparams _hp;
    private bool _disposed;

    // Pre-allocated logits download buffer (avoids GC allocation per token)
    private readonly float[] _logitsBuf;

    // GPU scratch buffers
    private readonly Tensor _hidden;     // [embDim]
    private readonly Tensor _residual;   // [embDim]
    private readonly Tensor? _parAttnOut; // [embDim] parallel-residual attn out (UseParallelResidual)
    private readonly Tensor _normBuf;    // [embDim]
    private readonly Tensor _q;          // [numHeads * headDim]
    private readonly Tensor _k;          // [numKvHeads * headDim]
    private readonly Tensor _v;          // [numKvHeads * headDim]
    private readonly Tensor _attnOut;    // [numHeads * headDim]
    private readonly Tensor _ffnGate;    // [intermDim]
    private readonly Tensor _ffnUp;      // [intermDim]
    private readonly Tensor _logits;     // [vocabSize]

    // Embedding table in VRAM (kept raw-quantized for Q4_K/Q6_K large vocabs, F32 for small/other).
    // _embDType records which path was taken so the lookup dispatches the matching shader.
    private readonly Tensor _gpuEmbedding;
    private readonly bool _embOnCpu;   // large non-Q4_K/Q6_K table (its F32 dequant would exceed 1 GiB): rows are dequantised on the CPU per token instead
    private readonly DType _embDType;

    // GPU weight tensors (Q4_K/Q6_K bytes uploaded to VRAM)
    private readonly Tensor[] _wAttnNorm;
    private readonly Tensor[] _wq, _wk, _wv, _wo;
    private readonly Tensor[] _wFfnNorm;
    private readonly Tensor[] _wGate, _wUp, _wDown;
    private readonly Tensor[]? _wGateInp, _wGateShexp, _wUpShexp, _wDownShexp;
    private readonly Tensor[][]? _wGateExps, _wUpExps, _wDownExps;
    private readonly Tensor _wOutputNorm;
    // LayerNorm models (NormRows): norm biases when the GGUF has them, else one shared zero bias.
    private readonly Tensor[]? _bAttnNorm, _bFfnNorm;
    private readonly Tensor? _bOutputNorm, _zeroEmbBias;
    private readonly bool _rmsNormBias;   // RMSNorm followed by an additive bias (phimoe attn/ffn/output norms)
    private Tensor? _bOutput;             // LM-head bias [vocab] (phimoe output.bias)
    private Tensor? _shexpGateLogit;      // [1] scalar: ffn_gate_inp_shexp . norm (qwen2moe shared-expert sigmoid gate)
    private float[]? _shexpGateBuf;
    private Tensor[]? _wGateInpShexp;
    private float[]?[]? _expProbsB;   // [L] per-layer selection bias (glm4moe exp_probs_b), null entries for layers without one
    private Tensor _dnGate = default!, _dnUp = default!;   // dense-FFN scratch (aliases _ffnGate/_ffnUp unless leading dense layers need a wider one)
    private bool _dnScratchOwned;
    /// <summary>MoE layers: every layer of a MoE model except the leading dense ones (glm4moe has one, DeepSeek-style).</summary>
    private bool IsMoeLayer(int layer) => _isMoE && layer >= _hp.LeadingDenseBlockCount;
    private Tensor _shGate = default!, _shUp = default!;   // shared-expert scratch (aliases _ffnGate/_ffnUp when widths match)
    private bool _shScratchOwned;
    // Non-gated FFN (GPT-2 / StarCoder2 / GPT-NeoX): _wGate[i] is null and the FFN is
    // down(gelu(up·x + b_up)) + b_down. The biases are null for models without them.
    private readonly bool _gatelessFfn;
    private readonly Tensor[]? _bFfnUp, _bFfnDown;
    // Apertus: xIELU instead of GELU on the non-gated FFN (per-layer scalars from ModelHyperparams).
    private readonly bool _xielu;
    // GPT-2 learned absolute position table (F32 in VRAM) and a one-row gather target.
    private readonly Tensor? _gpuPosEmbd, _posRow;
    // M-RoPE (qwen2vl / qwen3vl): per-token pair positions ([headDim/2] floats) for RoPEPairPositions, uploaded
    // before each token; null for every other model. Mirrors ForwardPass (MRopeImageLayout).
    private readonly Tensor? _mropePairPos;
    private readonly float[]? _mropePairPosHost;
    private readonly MRopeImageLayout _mropeImages = new();
    // Deepstack (Qwen3-VL, Granite 4.0 Vision): one [embDim] tensor per slice of the current multimodal token,
    // added before its mapped layer (ForwardPass.Decode RunTrunk). Null when the model has none.
    private readonly Tensor[]? _deepstack;
    private bool _deepstackActive;
    private readonly bool _partialRope;
    private readonly Tensor _wOutput;

    // Optional attention biases in VRAM (Qwen models)
    private readonly bool _hasAttnBias;
    // Qwen2 has Q/K/V bias but no output-projection bias — probed separately.
    private readonly bool _hasAttnOutputBias;
    private readonly Tensor[]? _bq, _bk, _bv, _bo;

    // Optional per-head Q/K RMSNorm weights in VRAM (Qwen3)
    private readonly bool _hasQkNorm;
    private readonly Tensor[]? _wqNorm, _wkNorm;

    // KV cache in VRAM: per-layer K and V buffers [maxSeqLen, kvDim]
    private readonly Tensor[] _gpuKCache;  // per layer (FP32, or FP32 window when TQ)
    private readonly Tensor[] _gpuVCache;  // per layer
    private readonly int _maxSeqLen;
    private int _kvLength; // current sequence length in cache

    /// <summary>Maximum sequence length (context size) configured for this forward pass.</summary>
    public int MaxSeqLen => _maxSeqLen;

    /// <summary>Vocabulary size of this model.</summary>
    public int VocabSize => _hp.VocabSize;

    /// <summary>
    /// Truncate the KV cache to the given length, discarding positions >= length.
    /// Used by speculative decoding to rewind rejected draft tokens.
    /// The GPU K/V cache is updated via the length counter (_kvLength); no VRAM data is erased
    /// since subsequent appends will overwrite those positions.
    /// </summary>
    public void TruncateTo(int length)
    {
        _mropeImages.TruncateTo(length);
        _kvLength = length;
        _tqCompressedLen = Math.Min(_tqCompressedLen, length);
        _kvCache.TruncateTo(length);
    }

    /// <inheritdoc />
    public bool SupportsPartialRewind => true;

    /// <inheritdoc />
    /// <remarks>TurboQuant compresses KV in place once it leaves the FP32 recent window, so
    /// those positions cannot be rewound into. Reported per read because it grows as decoding
    /// proceeds.</remarks>
    public int MinRewindLength => _tqEnabled ? _tqCompressedLen : 0;

    // ── Speculative-decode batched verify (issue #308) ───────────────────────────────────

    /// <summary>
    /// Maximum k for the speculative-decode batched verify — how many draft tokens
    /// <see cref="BatchVerify"/> will fold into one pass.
    /// </summary>
    /// <remarks>
    /// <para>This used to double as the batched-prefill chunk size, because both were bounded by the
    /// same shader constant. They are separate concerns and are now separately expressed: prefill
    /// asks <see cref="MaxPrefillChunk"/>, which reports the active matmul path's per-dispatch token
    /// cap. Verify keeps this one, since draft length is a property of the drafter — the number of
    /// tokens it is worth speculating — and not of how wide a matmul tile happens to be.</para>
    ///
    /// <para>Both are 16 today, so the split changes nothing on its own. It exists so a Path 2
    /// kernel with a wider tile can be given a wider prefill chunk without silently altering
    /// speculative-decode behaviour, which would confound the very measurement it is being written
    /// for.</para>
    ///
    /// <para>Raised 8 → 16 historically: for prefill that was a straight halving of the passes over
    /// the weights (267 tokens went from 34 passes to 17). The ceiling is per-lane register
    /// pressure — <c>acc[MAX_NTOK]</c> is one VGPR per token — which is exactly why the way past it
    /// is a different memory hierarchy level rather than a bigger number here.</para>
    /// </remarks>
    private const int MaxBatchVerifyK = 16;

    /// <summary>
    /// Largest batched-prefill chunk the active Vulkan matmul path can serve in one dispatch.
    /// </summary>
    /// <remarks>
    /// Reads through to <see cref="VulkanMatMulPathConfig.MaxTokensPerDispatch"/> rather than
    /// caching, so flipping <c>STINGRAY_VULKAN_MM_PATH</c> at runtime between A/B measurements
    /// takes effect without reloading the model — the same property that made the CPU's
    /// <c>GemmPathConfig</c> usable in a harness.
    /// </remarks>
    private static int MaxPrefillChunk => VulkanMatMulPathConfig.MaxTokensPerDispatch;

    /// <summary>
    /// Whether the weight-amortizing batched trunk (<see cref="BatchVerifyBatched"/>) is usable: a
    /// dense (non-MoE) model whose EVERY trunk matmul weight is Q4_K or Q6_K — the only dtypes
    /// <c>MatMulBatched</c> amortizes (every other dtype hits its per-token single-row fallback,
    /// which allocates/frees temp tensors mid-recording — a recording hazard, and no speedup). When
    /// false, <see cref="BatchVerify"/> uses the bit-exact <see cref="BatchVerifyKLoop"/>. Computed
    /// once in the ctor: Qwen3-8B-Q4_K_M ⇒ true; Qwen3-0.6B-Q8_0 ⇒ false (Q8_0 weights).
    /// </summary>
    private readonly bool _canBatchedTrunk;

    /// <summary>Test hook: whether <see cref="BatchVerify"/> takes the weight-amortizing batched
    /// trunk (true) or the K-loop fallback (false). True for an all-Q4_K/Q6_K dense model.</summary>
    internal bool CanBatchedTrunk => _canBatchedTrunk;
    /// <summary>The batched trunk is usable right now: statically capable, and (M-RoPE models) no image is registered, since images shift the RoPE positions of later text.</summary>
    private bool BatchedTrunkNow => _canBatchedTrunk && (_mropePairPos is null || _mropeImages.Count == 0);

    /// <summary>
    /// Forces <see cref="Prefill"/> onto the per-token <see cref="Forward"/> loop even when the
    /// batched path is available, so a parity test can run both over the same weights and compare.
    /// Also a kill-switch for the batched path: set <c>STINGRAY_VULKAN_NO_BATCHED_PREFILL=1</c>
    /// to fall back in the field without a rebuild.
    /// </summary>
    internal bool DisableBatchedPrefill { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_VULKAN_NO_BATCHED_PREFILL") == "1";

    /// <summary>
    /// Kill-switch / A-B hook for the flash attention kernel on the prefill path. Set
    /// <c>STINGRAY_VULKAN_NO_FLASH_ATTN=1</c> to fall back to the per-(head,query) batched
    /// kernel without a rebuild.
    /// </summary>
    internal bool DisableFlashAttention { get; set; } =
        Environment.GetEnvironmentVariable("STINGRAY_VULKAN_NO_FLASH_ATTN") == "1";

    /// <summary>
    /// Tokens per batched-prefill chunk. 0 (the default) means "as many as the active path allows"
    /// — see <see cref="MaxPrefillChunk"/>. Any explicit value is still clamped to that cap, so
    /// neither a test nor the environment can ask for a chunk the kernels would reject.
    /// </summary>
    /// <remarks>
    /// <c>STINGRAY_VULKAN_PREFILL_CHUNK</c> exposes it without a rebuild, which is what makes the
    /// chunk-size sweep possible: chunk size is inversely proportional to how many times prefill
    /// streams the weights, so sweeping it measures how much of prefill time is actually
    /// weight-bandwidth — the entire premise of a tiled Path 2 — using only kernels that already
    /// exist. Distinct from the CPU-side <c>STINGRAY_PREFILL_CHUNK</c>, which sizes continuous
    /// batching's admission chunks.
    /// </remarks>
    internal int PrefillChunkTokens { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_VULKAN_PREFILL_CHUNK"), out int c) && c > 0
            ? c : 0;

    // Batched-verify scratch buffers [K][dim] (token-major contiguous), lazily allocated by
    // EnsureBatchVerifyScratch on first use (K ≤ MaxBatchVerifyK) and freed in Dispose. Sized at
    // the single-query dims × the allocated K; reused across calls when K is non-decreasing.
    private int _bvK;                          // K the buffers below are currently sized for (0 = unallocated)
    private Tensor _hiddenK = default!;        // [K * embDim]
    private Tensor _residualK = default!;      // [K * embDim]
    private Tensor? _parAttnOutK;              // [K * embDim] parallel-residual attn out (UseParallelResidual)
    private Tensor _normK = default!;          // [K * embDim]
    private Tensor _qK = default!;             // [K * numHeads * headDim]
    private Tensor _kK = default!;             // [K * numKvHeads * headDim]
    private Tensor _vK = default!;             // [K * numKvHeads * headDim]
    private Tensor _attnOutK = default!;       // [K * numHeads * headDim]
    private Tensor? _flashQSlice;              // [FlashAttentionMaxQueries * numHeads * headDim] scratch for sliced flash attention (prefill chunks above 16 queries)
    private Tensor? _flashOutSlice;            // same size, the slice kernel's output
    private Tensor _ffnGateK = default!;       // [K * ffnScratchDim]
    private Tensor _ffnUpK = default!;         // [K * ffnScratchDim]
    private Tensor _logitsK = default!;        // [K * vocabSize]
    private float[]? _logitsKBuf;              // host download buffer [K * vocabSize]

    /// <summary>
    /// Whether <see cref="BatchVerify"/> can run on this Vulkan dense full-offload pass. Gated to
    /// the dense path (non-Gemma-4 — its per-layer head_dim / SWA rings / shared-KV / softcap need
    /// a separate batched path, a later PR — and non-TurboQuant, whose ring bookkeeping breaks the
    /// contiguous [startPos, startPos+k) layout) with an uncompacted cache. Mirrors
    /// <see cref="CudaForwardPass.SupportsBatchVerify"/>: a CONFIGURED SnapKV budget does not
    /// disable verify — only an actual prefill-time eviction does (then physical slot != logical
    /// position and the cache geometry the K-loop relies on no longer holds), so this flips false
    /// after such a prefill and the speculative decoder (which re-checks per step) degrades to
    /// sequential verify.
    /// </summary>
    public bool SupportsBatchVerify => !_isGemma4 && !_tqEnabled && !_kvEvicted;

    /// <summary>
    /// Batched k-token verify for single-user speculative decoding (issue #308): processes
    /// <paramref name="tokens"/> over the cache starting at <paramref name="startPos"/> (the cache
    /// must hold exactly <paramref name="startPos"/> positions), returning <c>result[i]</c> = logits
    /// after <c>tokens[i]</c>. All k K/V entries are appended at contiguous positions
    /// [<paramref name="startPos"/>, <paramref name="startPos"/> + k); the caller rewinds rejected
    /// tokens via <see cref="TruncateTo"/>.
    /// <para>The payoff path (issue #308 PR1c): when <see cref="_canBatchedTrunk"/> (a dense model
    /// whose every trunk matmul weight is Q4_K or Q6_K), this dispatches to
    /// <see cref="BatchVerifyBatched"/>, which streams the K draft tokens through ONE command buffer
    /// and reads each weight matrix from VRAM exactly once via <c>MatMulBatched</c> (the
    /// weight-amortization). Otherwise (mixed/other weight dtype) it falls back to
    /// <see cref="BatchVerifyKLoop"/>, the bit-exact K-sequential-<see cref="Forward"/> reference.
    /// k == 1 short-circuits to a single <see cref="Forward"/> (mirrors CUDA). The batched path is
    /// bit-exact to the K-loop by construction (<c>MatMulBatched</c> is bit-identical to single-row
    /// matvec, the gather/scatter copies are exact, and the per-token RmsNorm/QK-norm/RoPE/append/
    /// attention reuse the single-query shaders with the same positions/seqLens).</para>
    /// </summary>
    public float[][] BatchVerify(int[] tokens, int startPos)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (!SupportsBatchVerify)
            throw new NotSupportedException(
                "BatchVerify requires a dense (non-Gemma-4, non-TurboQuant) Vulkan pass with an " +
                "uncompacted cache. Check SupportsBatchVerify before calling.");
        int k = tokens.Length;
        if (k == 0) return Array.Empty<float[]>();
        if (startPos < 0 || startPos + k > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos),
                $"BatchVerify range [{startPos}, {startPos + k}) exceeds the context window (maxSeqLen={_maxSeqLen}).");

        // k == 1 has nothing to amortize — one Forward is strictly cheaper than the batched
        // gather/scatter machinery (and bit-identical). Mirrors CudaForwardPass.BatchVerify.
        if (k == 1)
        {
            TruncateTo(startPos);
            return [Forward(tokens[0], startPos).ToArray()];
        }

        if (BatchedTrunkNow && k <= MaxBatchVerifyK)
            return BatchVerifyBatched(tokens, startPos);

        return BatchVerifyKLoop(tokens, startPos);
    }

    /// <summary>
    /// FOUNDATION K-loop reference: loops the single-query <see cref="Forward"/> k times. Establishes
    /// the contiguous-append semantics and the rollback contract; bit-identical to k sequential
    /// <see cref="Forward"/> calls by construction (it IS those calls). Used as the fallback when the
    /// model's trunk weights are not all Q4_K/Q6_K, and as the parity oracle for the batched path.
    /// </summary>
    private float[][] BatchVerifyKLoop(int[] tokens, int startPos)
    {
        int k = tokens.Length;
        // The cache must hold exactly startPos positions; soft-truncate to make it so (the K-loop
        // then appends the k K/V rows over any stale rewound slots, position by position).
        TruncateTo(startPos);
        var result = new float[k][];
        for (int i = 0; i < k; i++)
            // Forward appends one K/V slot at startPos+i and returns logits-after-tokens[i]; the
            // returned span is reused across calls, so copy each. After the loop the cache holds
            // startPos+k positions — matching "all k K/V entries appended".
            result[i] = Forward(tokens[i], startPos + i).ToArray();
        return result;
    }

    // CPU KV cache kept for fallback (not used when GPU attention works)
    private readonly Engine.KvCache _kvCache;

    // TurboQuant GPU state (null when TQ disabled)
    private readonly bool _tqEnabled;
    private readonly int _tqFp32Window;
    private readonly int _tqBlockBytes;
    private Tensor[]? _gpuTqKCache;    // per layer, compressed VRAM
    private Tensor[]? _gpuTqVCache;    // per layer, compressed VRAM
    private Tensor[]? _gpuSignPatterns;  // [numKvHeads * headDim] sign flips, per layer
    private Tensor? _gpuCodebook;      // [8] centroids (3-bit)
    private Tensor? _gpuBoundaries;    // [7] decision boundaries
    private Tensor? _rotatedQ;         // [numHeads * headDim] WHT-rotated query
    private Tensor? _evictK;           // [numKvHeads * headDim] scratch for evicted FP32 entry
    private Tensor? _evictV;
    private Tensor _attnScoresScratch = default!; // [numHeads * maxSeqLen] long-context softmax-score spill; 1-float placeholder for short contexts

    // Flash-decoding split-KV (issue #312): OPT-IN, DEFAULT-OFF via STINGRAY_VULKAN_SPLIT_DECODE.
    // When enabled (and maxSeqLen > 4096 with a representable split count), the fp32 decode
    // attention parallelizes its long-context KV scan across numHeads × nSplits workgroups and
    // LSE-merges the partials, mirroring CUDA's STINGRAY_SPLIT_DECODE. Default-ON (measured ~2×
    // decode at 10.5K ctx vs the VRAM score-spill; the win grows with context); the ≤4096 path
    // is untouched. STINGRAY_VULKAN_SPLIT_DECODE=0 reverts to the spill path (kill switch).
    private readonly bool _splitKvEnabled =
        Environment.GetEnvironmentVariable("STINGRAY_VULKAN_SPLIT_DECODE") != "0";

    /// <summary>
    /// Minimum decode position at which the split-KV (flash-decoding) attention path engages.
    ///
    /// <para>Was 4096, on the assumption that the single-workgroup-per-head scan only collapses
    /// past the 4096-slot shared-memory fast path. Measurement contradicted that: decode fell
    /// 17.8 -> 10.1 -> 6.4 t/s at 267 / 773 / 1621 tokens, entirely inside the supposedly-fast
    /// region, and engaging split-KV there gained +17% / +23% / +33% respectively. Every context
    /// measured — down to a 43-token prompt — was at worst neutral, so the threshold now sits low
    /// enough to actually reach the contexts where decode degrades.</para>
    ///
    /// <para>Note the split count is <c>ceil(seqLen/512)</c>, so below ~512 positions this selects
    /// a one-split partial+combine rather than a real split; the measured gain there is smaller and
    /// its mechanism (most likely avoiding the global score-spill buffer the single-query kernel
    /// uses) was not separately confirmed. Tunable via
    /// <c>STINGRAY_VULKAN_SPLIT_DECODE_MIN</c>; <c>STINGRAY_VULKAN_SPLIT_DECODE=0</c> still
    /// disables the path outright.</para>
    /// </summary>
    private static readonly int SplitKvMinPosition =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_VULKAN_SPLIT_DECODE_MIN"), out var v) && v > 0
            ? v : 256;
    private Tensor? _splitKvPartialO;   // [numHeads * maxSplits * headDim] un-normalized weighted-V numerators
    private Tensor? _splitKvPartialMeta; // [numHeads * maxSplits * 2] (m_i, l_i) per (head, split)
    private Tensor? _routerLogits;
    private Tensor? _moeSharedOut;
    private Tensor? _moeExpertOut;
    private int _tqCompressedLen;      // positions in TQ storage
    private int _fp32WriteIdx;         // ring buffer write position in FP32 window
    private int _fp32Count;            // number of FP32 positions currently stored

    private readonly int _embDim, _headDim, _numHeads, _numKvHeads, _headsPerKvGroup, _intermDim, _expertDim;
    private readonly bool _isMoE, _hasSharedExpert;
    private readonly float[]? _routerBuf;

    // SnapKV (#59) — prefill-time eviction by attention-weight scoring. Mirrors
    // the CudaForwardPass layout. Every layer in GpuForwardPass is an attention
    // layer, so no per-layer-type filter on the capture.
    private readonly SnapKvConfig _snapKvCfg;
    private readonly int _snapKvEffectiveBudget;
    // Hidden-state taps (PR #413 contract). The dense Forward records every dispatch into one
    // command buffer, so a tapped layer cannot simply download mid-record: capture splits the
    // submission the same way the Gemma 4 bisect probe does (barrier → download → submit →
    // resume recording). Taps are therefore a diagnostic/draft-conditioning facility, not a
    // fast path — enabling them costs one submit per tapped layer per token.
    private HiddenTapBuffer? _taps;
    private float[]? _tapScratch;

    private Tensor? _snapKvQCapture;     // [numLayers × W × qDim] f32, captured during Prefill
    private int _snapKvQCaptureW;        // cached W the buffer was sized for
    private Tensor? _snapKvScoreAccum;   // [maxSeqLen] f32, per-position importance accumulator
    private Tensor? _snapKvScoreScratch; // [numHeads × maxSeqLen] f32, lazy scratch for the score kernel
    private bool _snapKvScoreScratchOwned; // false if aliased to _attnScoresScratch
    private int _snapKvCaptureSlot = -1; // 0..W-1 for tokens in the capture window; -1 otherwise
    // True once a prefill-time SnapKV eviction has actually compacted the cache, so the
    // physical slot layout no longer equals the logical position. Mirrors CudaForwardPass's
    // `_kvEvictedCount > 0` guard: a CONFIGURED-but-unevicted budget keeps this false (and
    // BatchVerify available). Set in ApplySnapKvEviction, reset in ResetCache.
    private bool _kvEvicted;

    // KV-cache store dtype (issues #311 / #325). Float32 (default) keeps the original fp32 cache;
    // BFloat16 selects the half-width KV path (stored as IEEE fp16 packed two-per-uint — more
    // precise than bf16 for the small KV magnitudes, and packHalf2x16 is core GLSL so no device
    // extension is needed); Q8_0 selects the block-quantized store (34 bytes per 32 elements,
    // ~4× smaller than fp32) added in #325. Arithmetic everywhere stays fp32 — only the stored
    // value is narrowed.
    private readonly DType _kvDType;

    // ── Gemma 4 (issue #309) ────────────────────────────────────────────────
    // The whole gemma4 trunk is dispatched from ForwardGemma4 when _isGemma4. The
    // per-layer head_dim varies (256 SWA / 512 global), so _maxHeadDim sizes the
    // Q/K/V/attnOut scratch for the widest layer and per-layer Tensor VIEWS carve
    // out the active rows. PLE (embedding_length_per_layer_input > 0) and shared-KV
    // layers (shared_kv_layers > 0) are wired in issue #351 — the E4B family enables
    // both (PLE injection per layer + a KV-share tail aliased to its source layer).
    private readonly bool _isGemma4;
    private readonly int _maxHeadDim;
    private readonly float _ropeThetaSwa;
    // Per-layer post-norms (sandwich norm), per-head Q/K norm, per-layer output scale.
    private readonly Tensor[]? _wPostAttnNorm;
    // afmoe (and Muse-Glimmer on the CPU): per-layer attention output gate, attn *= sigmoid(attn_gate . attn_norm_out) before the output projection.
    private readonly Tensor[]? _wAttnGate;
    private readonly Tensor? _attnGateBuf;
    private readonly Tensor[]? _wPostFfwNorm;
    private readonly Tensor[]? _wQNormG4;   // per-layer attn_q_norm (gemma4; [layerHd])
    private readonly Tensor[]? _wKNormG4;   // per-layer attn_k_norm (gemma4; [layerHd])
    private readonly float[]? _layerOutputScale;
    // Optional rope_freqs.weight table (size = maxHeadDim/2), applied on global layers only.
    private readonly Tensor? _gpuRopeFreqs;
    // Non-Gemma-4 RoPE frequency factors: rope_freqs.weight (Llama-3.1-style, Apertus) or LongRoPE
    // rope_factors_short/long (chosen by context size, as ForwardPass does), plus LongRoPE's
    // cos/sin scale. Null for plain RoPE.
    private readonly Tensor? _ropeFactors;
    private readonly float _ropeMscale = 1f;

    // Layers whose K/V cache aliases another layer's (Gemma 4 shared-KV tail, issue #351);
    // Dispose must NOT free their cache handles (the source layer owns + frees them).
    private readonly HashSet<int> _kvAliasedLayers = new();

    // ── Gemma 4 PLE (per-layer token embeddings, issue #351) ─────────────────
    // The big per_layer_token_embd table stays CPU-resident (mmap, ~3–4 GB); one row is
    // gathered + dequant'd per token and uploaded. model_proj/proj_norm + the per-layer
    // inp_gate/proj/post_norm are GPU-resident. All non-null only when _hasPle.
    private readonly bool _hasPle;
    private readonly int _pleWidth;
    private readonly GgufTensorInfo _pleTokenEmbedInfo;  // CPU-resident raw table (mmap)
    private readonly float[]? _pleRowHost;               // [stackedDim] CPU gather+dequant scratch
    private readonly Tensor? _gpuPleRow;                 // [stackedDim] uploaded per token
    private readonly Tensor? _gpuPerLayerModelProj;      // [stackedDim, embDim] via UploadWeight
    private readonly Tensor? _gpuPerLayerProjNorm;       // [pleWidth]
    private readonly Tensor[]? _gpuInpGate;              // [L] blk.i.inp_gate.weight  ([pleWidth,embDim])
    private readonly Tensor[]? _gpuPleProj;              // [L] blk.i.proj.weight       ([embDim,pleWidth])
    private readonly Tensor[]? _gpuPlePostNorm;          // [L] blk.i.post_norm.weight  ([embDim])
    private readonly Tensor? _gpuProjPerLayer;           // [stackedDim] proj cache per token
    private readonly Tensor? _gpuPleSlice;               // [pleWidth] extracted slice for GeluTanhMul
    private readonly Tensor? _gpuPleX;                   // [pleWidth] inner gate scratch
    private readonly Tensor? _gpuPleY;                   // [embDim] inner proj scratch

    /// <summary>
    /// Choose the KV-cache dtype when the caller did not ask for one (perf-loop iteration 46).
    ///
    /// <para><b>bf16 is the Vulkan default.</b> Measured on this repo's reference part against the
    /// previous default (fp32, which lets SnapKV auto-enable) on a 3239-token prompt:
    /// prefill 47.6 → 52.2 t/s, decode 6.1 → 9.4 t/s, and it keeps the FULL context instead of
    /// letting SnapKV evict it to a 1024-position budget. Perplexity cost is +0.023%
    /// (19.2197 → 19.2241, iteration 45) with no concentration in the deep-context bucket.</para>
    ///
    /// <para>Every case below is one where the narrowed store would otherwise THROW. Because this
    /// is a default rather than a request, falling back to fp32 is the correct response — a user
    /// who never mentioned a KV dtype must not have <c>--tq</c> broken by one. An EXPLICIT
    /// <c>--kv-type bf16</c> still takes the strict path and throws, since silently ignoring it
    /// would be worse than failing.</para>
    /// </summary>
    /// <summary>
    /// The KV-cache element type this pass actually allocated. Since the dtype can now be CHOSEN
    /// (bf16 by default) and then downgraded on a conflict, callers that report or label the
    /// configuration must read it from here rather than re-deriving it from the environment.
    /// </summary>
    public DType KvCacheDType => _kvDType;

    /// <summary>
    /// Whether a narrowed KV store is actually usable for this model/config — the same conditions
    /// the constructor throws on, expressed as a predicate so the defaulted path can fall back
    /// instead of failing. Deliberately conservative: anything not clearly supported returns false.
    /// </summary>
    internal static bool CanNarrowKv(DType kv, ModelHyperparams hp, bool tqEnabled, SnapKvConfig snapKv)
    {
        if (kv is not (DType.BFloat16 or DType.Q8_0)) return false;
        if (tqEnabled) return false;
        if (snapKv.IsBudgetExplicit && snapKv.Budget > 0) return false;
        if (kv == DType.BFloat16 && (hp.HeadDim & 1) != 0) return false;
        if (kv == DType.Q8_0 && ((hp.NumKvHeads * hp.HeadDim) & 31) != 0) return false;
        return true;
    }

    internal static DType ChooseDefaultKvDType(ModelHyperparams hp, bool tqEnabled, SnapKvConfig snapKv)
        => CanNarrowKv(DType.BFloat16, hp, tqEnabled, snapKv) ? DType.BFloat16 : DType.Float32;

    /// <summary>
    /// Why this pass cannot run <paramref name="model"/> correctly, or null when it can. The Vulkan
    /// layer loop is RMSNorm or LayerNorm (+bias), sequential or parallel residual, gated FFN (SiLU,
    /// or Gemma's GELU-tanh) without biases or non-gated GELU FFN (+ biases), RoPE (full, or partial
    /// NEOX) or GPT-2's learned position table, and plain wk/wv (or fused attn_qkv) — it has no
    /// ReLU² MLP, no LayerNorm QK-norm, and no MLA. A model
    /// needing any of those would load fine and then compute silently wrong logits, so callers
    /// (CLI, server loader) use this to fall back to the CPU pass with a note instead.
    /// </summary>
    public static string? UnsupportedReason(GgufModel model, ModelHyperparams hp)
    {
        if (hp.KvLoraRank > 0) return "MLA attention (deepseek2)";
        if (hp.InputEmbeddingRmsNorm || hp.PostNormEps > 0f)
            return "attention output gate / embedding norm (muse-glimmer, CPU only)";
        if (hp.UsesLayerNorm && hp.HasQkNorm) return "LayerNorm QK-norm";
        if (hp.RopeDim > 0 && hp.RopeDim < hp.HeadDim && !hp.IsNeoxRope) return "partial non-NEOX RoPE";
        bool gateless = model.FindTensor("blk.0.ffn_gate.weight") is null && model.FindTensor("blk.0.ffn_gate_exps.weight") is null
            && !(model.FindTensor("blk.0.ffn_up.weight") is { } up && up.Dimensions[^1] == 2L * hp.IntermediateDim);
        // Non-gated GELU (GPT-2 / StarCoder2 / GPT-NeoX) and xIELU (Apertus) run on the GPU;
        // ReLU² (JAIS-2) does not yet.
        if (gateless && hp.UsesReluSquared) return "non-gated ReLU² FFN";
        if (!gateless && model.FindTensor("blk.0.ffn_up.bias") is not null) return "gated FFN with biases";
        return null;
    }

    /// <summary>
    /// <see cref="UnsupportedReason"/> for the GPU passes other than a full Vulkan offload —
    /// <see cref="HybridForwardPass"/> (Vulkan -g N), <see cref="CudaForwardPass"/> and
    /// <see cref="CudaHybridForwardPass"/>. The features added to the full Vulkan pass in the
    /// 2026-09-26 "GPU for LLMs" work (fused attn_qkv / gate+up, LayerNorm, parallel residual,
    /// partial RoPE, non-gated FFN, FFN biases, learned positions) are not in those layer loops:
    /// a fused-QKV model faults on a missing attn_q tensor and the rest compute wrong logits.
    /// </summary>
    public static string? PartialOffloadUnsupportedReason(GgufModel model, ModelHyperparams hp)
    {
        if (UnsupportedReason(model, hp) is { } reason) return reason;
        // The attention output gate (afmoe) is implemented in the full Vulkan pass only; the hybrid and CUDA loops have no gate.
        if (hp.AttentionOutputGate) return "attention output gate (full Vulkan offload only)";
        // glm4moe: only the full Vulkan pass (and so the Vulkan layer split) has the dense-then-MoE layer mix and selection-bias routing.
        if (hp.IsMoE && hp.LeadingDenseBlockCount > 0) return "MoE with leading dense layers (full Vulkan offload only)";
        if (hp.IsMoE && hp.ExpertGatingFunc == 2 && !hp.UseSigmoidGating) return "selection-bias expert routing (full Vulkan offload only)";
        if (model.FindTensor("blk.0.attn_qkv.weight") is not null) return "fused attn_qkv (full Vulkan offload only)";
        if (hp.UsesLayerNorm) return "LayerNorm (full Vulkan offload only)";
        if (hp.UseParallelResidual) return "parallel residual (full Vulkan offload only)";
        if (hp.RopeDim > 0 && hp.RopeDim < hp.HeadDim) return "partial RoPE (full Vulkan offload only)";
        if (model.FindTensor("blk.0.ffn_gate.weight") is null && model.FindTensor("blk.0.ffn_gate_exps.weight") is null)
            return "non-gated or fused gate/up FFN (full Vulkan offload only)";
        if (model.FindTensor("blk.0.ffn_up.bias") is not null) return "FFN biases (full Vulkan offload only)";
        if (model.FindTensor("position_embd.weight") is not null) return "learned position table (full Vulkan offload only)";
        if (hp.QkNormAfterRope) return "QK-norm after RoPE (full Vulkan offload only)";
        return null;
    }

    /// <summary>
    /// Logit soft-capping (Gemma 2) is applied nowhere on the Vulkan hybrid: the final cap exists only in the full Vulkan pass and the attention cap in no GPU
    /// pass (the planner keeps Gemma 2 on the CPU, <c>SupportedBackends = Cpu</c>; the full pass measured perplexity 15.38 against 12.58 on the CPU). The
    /// embedding, residual, logit and attention scale fields (Granite, Gemma 3) and the sliding-window RoPE base are applied by <see cref="HybridForwardPass"/>:
    /// measured 2026-10-31 against the CPU pass, minimum per-step cosine 0.996 (Granite 3.3-2B) and 0.990 (gemma-3-4b) at <c>-g 8</c> and <c>-g 20</c>.
    /// </summary>
    internal static string? UnappliedSoftcapReason(ModelHyperparams hp) =>
        hp.FinalLogitSoftcap > 0f || hp.AttnLogitSoftcap > 0f
            ? "logit soft-capping (Gemma 2; the planner runs it on the CPU)"
            : null;

    /// <summary><see cref="PartialOffloadUnsupportedReason"/> plus <see cref="UnappliedSoftcapReason"/>: what the Vulkan hybrid (<c>-g N</c>) cannot run.</summary>
    public static string? VulkanHybridUnsupportedReason(GgufModel model, ModelHyperparams hp) =>
        PartialOffloadUnsupportedReason(model, hp) ?? UnappliedSoftcapReason(hp);
    public GpuForwardPass(GgufModel model, VulkanBackend gpu, ModelHyperparams hp,
        int maxContextLength = 0, bool enableTurboQuant = false, int tqFp32Window = 256, int tqBits = 3,
        DType? kvDtype = null, int layerLimit = int.MaxValue,
        EngineSettings? settings = null)
    {
        _settings = settings ?? EngineSettings.FromEnvironment();
        InitCpuPrefillHandoff();
        if (hp.InputEmbeddingRmsNorm || hp.PostNormEps > 0f)
            throw new NotSupportedException("GpuForwardPass has no path for muse-glimmer's attention output gate / embedding norm; use the CPU pass (-g 0).");
        // Gemma 4 master switch: hp.LayerHeadDim is non-null only for gemma4-family models.
        // The full gemma4 trunk (per-layer head_dim, SWA, dual RoPE + rope_freqs, sandwich
        // norms, V-norm, attn_scale=1.0, final softcap, k_eq_v globals) is implemented in
        // ForwardGemma4 / RunGemma4Layers (issue #309); PLE injection + shared-KV aliasing
        // are wired in issue #351 (the E4B family). Narrowed KV (bf16 / q8_0) is wired in
        // issue #351 Phase 2 — the per-layer append/attention now dtype-branch like the dense
        // path. TurboQuant remains unsupported on the gemma4 path and is rejected up front.
        _isGemma4 = hp.LayerHeadDim is not null;
        // Layer split (VulkanLayerSplitForwardPass): only layers [0, limit) get weights and KV on
        // the GPU; the rest run on the CPU.
        LayerLimit = layerLimit;
        _residentLayers = Math.Min(hp.NumLayers, layerLimit);
        if (_isGemma4)
        {
            if (enableTurboQuant)
                throw new NotSupportedException("TurboQuant is not supported for Gemma 4 on Vulkan.");
        }

        _model = model;
        _gpu = gpu;
        _hp = hp;
        _tqEnabled = enableTurboQuant;
        // Read the SnapKV env config early — ChooseDefaultKvDType needs to know whether a budget was
        // explicitly requested before it can pick. FromEnvironment is a pure env parse; _snapKvCfg
        // is assigned from it again below where the rest of the SnapKV wiring happens.
        bool kvExplicit = kvDtype.HasValue;
        _kvDType = kvDtype ?? ChooseDefaultKvDType(hp, enableTurboQuant, _settings.SnapKv);

        // Per-layer-max head_dim (gemma4: 256 SWA / 512 global). Mirrors CudaForwardPass.
        _maxHeadDim = hp.HeadDim;
        if (hp.LayerHeadDim is { } lhdMax)
            for (int i = 0; i < hp.NumLayers; i++)
                if (lhdMax[i] > _maxHeadDim) _maxHeadDim = lhdMax[i];
        _ropeThetaSwa = hp.RopeThetaSwa;

        // Safety net for the defaulted path (iteration 46). ChooseDefaultKvDType already avoids
        // every rejection below, but those are TWO lists that must agree, and this codebase has
        // been bitten before by a constraint duplicated in two places drifting apart (the split-KV
        // CHUNK constant, iteration 36). So rather than trust the lists, re-check here: a narrowing
        // that the caller never asked for downgrades to fp32 instead of throwing. An explicit
        // request still takes the strict path below and fails loudly.
        if (!kvExplicit && _kvDType != DType.Float32 &&
            !CanNarrowKv(_kvDType, hp, _tqEnabled, _settings.SnapKv))
            _kvDType = DType.Float32;

        // Issues #311 / #325: the Vulkan KV cache supports fp32, a half-width (bf16) store, and a
        // block-quantized q8_0 store. Reject anything else up front rather than silently mis-store.
        bool kvNarrowed = _kvDType != DType.Float32;
        if (kvNarrowed && _kvDType is not (DType.BFloat16 or DType.Q8_0))
            throw new NotSupportedException(
                "Vulkan KV cache supports fp32, bf16, and q8_0 only (issue #325).");
        // The bf16 path packs two fp16 per uint, so each KV head must START on a uint-word
        // boundary for the AttentionBf16 two-at-a-time reads (issue #324) to address words
        // correctly: a head begins at kv_head*head_dim, which is word-even iff head_dim itself
        // is even. True for all supported head dims (64/128/256), but enforce it so a future
        // odd-head_dim model fails loudly instead of corrupting KV reads.
        if (_kvDType == DType.BFloat16 && (hp.HeadDim & 1) != 0)
            throw new NotSupportedException(
                $"bf16 KV requires an even head dimension; got {hp.HeadDim}. " +
                "Use fp32 KV (issue #324).");
        // The q8_0 path quantizes per 32-element block (one thread per block), so a KV row must
        // be a multiple of 32 for blocks to align to row boundaries (no straddling).
        if (_kvDType == DType.Q8_0 && ((hp.NumKvHeads * hp.HeadDim) & 31) != 0)
            throw new NotSupportedException(
                $"q8_0 KV requires kvDim % 32 == 0; got {hp.NumKvHeads}*{hp.HeadDim}. " +
                "Use fp32 or bf16 (issue #325).");
        // bf16 KV narrows the store the same way TurboQuant does; the two are mutually
        // exclusive (TQ owns the KV quantization).
        if (kvNarrowed && _tqEnabled)
            throw new NotSupportedException(
                $"STINGRAY_KV_DTYPE={_kvDType} + TurboQuant is not supported on Vulkan " +
                "(TQ owns the KV quantization). Use one or the other (issue #311).");

        if (maxContextLength > 0)
        {
            _maxSeqLen = Math.Min(maxContextLength, hp.ContextLength);
        }
        else if (enableTurboQuant)
        {
            _maxSeqLen = EstimateMaxContextTq(model, gpu, hp, tqFp32Window, tqBits);
        }
        else
        {
            _maxSeqLen = EstimateMaxContext(model, gpu, hp, _kvDType);
        }

        _tqFp32Window = enableTurboQuant ? Math.Min(tqFp32Window, _maxSeqLen) : 0;
        _tqBlockBytes = enableTurboQuant ? TurboQuantOps.BlockSize(tqBits, hp.HeadDim) : 0;

        // Bookkeeping-only: KV lives in GPU buffers, this tracks only the position counter.
        // Allocating the full host K/V buffers is pure waste (tens of GB at long ctx, #179).
        _kvCache = Engine.KvCache.CreateBookkeepingOnly(hp.NumLayers, _maxSeqLen, hp.NumKvHeads, hp.HeadDim);
        // The Vulkan narrowed-KV store is IEEE FP16, not bfloat16, despite the selector being
        // STINGRAY_KV_DTYPE=bf16 and the internal DType being BFloat16. The shaders pack and
        // unpack with unpackHalf2x16 (Shaders.cs:2374, 2674, 2725), which is half-precision by
        // definition; Shaders.cs:2320 already records the discrepancy in passing.
        //
        // Reporting it as "bf16" is actively misleading rather than merely untidy: the two formats
        // differ in the property that matters for a KV cache. FP16 carries 10 mantissa bits but
        // saturates at 65504, so a large activation OVERFLOWS to infinity; BF16 carries 7 mantissa
        // bits with full F32 exponent range and cannot. Anyone diagnosing an inf/NaN in attention,
        // or porting this scheme to another backend on the assumption that it is range-safe, is
        // misled by the label. Diagnostics therefore state the physical format.
        //
        // The env var and DType spelling are left alone deliberately — renaming those is a public
        // API change and CUDA's bf16 path (CudaForwardPass.cs) genuinely is bfloat16, so the
        // selector is not simply wrong, it is overloaded across backends.
        string kvTag = _kvDType switch
        {
            DType.BFloat16 => " [KV fp16 (selector: bf16; Vulkan stores IEEE half)]",
            DType.Q8_0 => " [KV q8_0]",
            _ => "",
        };
        Console.Error.WriteLine($"[GpuForwardPass] Context size: {_maxSeqLen} (model max: {hp.ContextLength})" +
            $"{(enableTurboQuant ? " [TQ3]" : "")}{kvTag}");

        _embDim = hp.EmbeddingDim;
        _headDim = hp.HeadDim;
        _numHeads = hp.NumHeads;
        _numKvHeads = hp.NumKvHeads;
        _headsPerKvGroup = hp.NumHeads / hp.NumKvHeads;
        _intermDim = hp.IntermediateDim;
        _expertDim = hp.IsMoE ? hp.ExpertIntermediateDim : 0;
        _isMoE = hp.IsMoE;
        _hasSharedExpert = hp.HasSharedExpert;
        if (_tqEnabled && _headDim is not 128 and not 256)
            throw new NotSupportedException($"TurboQuant currently supports head dimensions 128 and 256; model head dim is {_headDim}.");
        _routerBuf = _isMoE ? new float[hp.NumExperts] : null;
        if (_isMoE && hp.ExpertGatingFunc == 2 && !hp.UseSigmoidGating) _expProbsB = new float[]?[hp.NumLayers];

        // SnapKV (issue #59) — gated by STINGRAY_SNAPKV_BUDGET. Buffers are lazily
        // allocated on the first active prefill in Prefill(). Composition with
        // TurboQuant requires per-block ring bookkeeping that doesn't yet exist
        // (issue #60); explicit opt-in + TQ is rejected up front, and the auto
        // path stays disabled when TQ is on. Mirrors CudaForwardPass.
        _snapKvCfg = _settings.SnapKv;
        if (_tqEnabled && _snapKvCfg.IsBudgetExplicit && _snapKvCfg.Budget > 0)
            throw new NotSupportedException(
                "SnapKV + TurboQuant composition is not yet implemented (issue #60). " +
                "Set STINGRAY_SNAPKV_BUDGET=0 to disable or disable --tq.");
        // Issues #311 / #325: SnapKV's score/compact shaders read the cache as fp32 floats, so
        // they would read garbage from a narrowed buffer (fp16-packed for bf16, block-quantized
        // for q8_0). Narrowed KV + SnapKV is not yet wired; reject an explicit budget and force
        // the auto path off (the narrowed store already shrinks the KV footprint SnapKV chases).
        if (kvNarrowed && kvExplicit && _snapKvCfg.IsBudgetExplicit && _snapKvCfg.Budget > 0)
            throw new NotSupportedException(
                $"STINGRAY_KV_DTYPE={_kvDType} + SnapKV is not yet implemented on Vulkan " +
                "(SnapKvScore/KvCompact read the cache as fp32, but the narrowed store packs it; " +
                "issue #325). Set STINGRAY_SNAPKV_BUDGET=0 to disable SnapKV.");
        if (_isGemma4)
        {
            // SnapKV cannot compose with Gemma 4: its score/compaction shaders use the uniform
            // _numHeads/_headDim, but gemma4 caches are per-layer-dimensioned (head_dim 256 SWA /
            // 512 global, per-layer KV heads), so eviction would mis-index and corrupt the cache.
            // Force it off (mirrors CudaForwardPass); warn only if a budget was explicitly set.
            if (_snapKvCfg.IsBudgetExplicit && _snapKvCfg.Budget > 0)
                Console.Error.WriteLine(
                    "[GpuForwardPass] SnapKV is not supported for Gemma 4 (per-layer head_dim / SWA); " +
                    "ignoring the budget and using the full KV cache.");
            _snapKvEffectiveBudget = 0;
        }
        else if (_snapKvCfg.IsBudgetExplicit)
        {
            _snapKvEffectiveBudget = _snapKvCfg.Budget;
        }
        else if (_tqEnabled)
        {
            _snapKvEffectiveBudget = 0;
        }
        else if (kvNarrowed)
        {
            // A narrowed store (bf16/q8_0) already shrinks the KV footprint (the memory win SnapKV
            // auto-enable chases), and the compaction shaders read fp32; don't auto-enable
            // eviction on the packed cache (issues #311 / #325).
            _snapKvEffectiveBudget = 0;
        }
        else
        {
            long fullCacheBytes = (long)_hp.NumLayers * _maxSeqLen
                                * _numKvHeads * _headDim * 2 * sizeof(float); // K + V, fp32
            _snapKvEffectiveBudget = SnapKvConfig.ComputeAutoBudget(_maxSeqLen, fullCacheBytes);
            if (_snapKvEffectiveBudget > 0)
            {
                Console.Error.WriteLine(
                    $"[GpuForwardPass] SnapKV auto-enabled: budget={_snapKvEffectiveBudget}, " +
                    $"window={_snapKvCfg.Window}, recency={_snapKvCfg.Recency} " +
                    $"(full cache ~{fullCacheBytes / (1024.0 * 1024.0):F0} MiB; " +
                    "set STINGRAY_SNAPKV_BUDGET=0 to disable).");
            }
        }

        // Allocate GPU scratch buffers
        _hidden = gpu.Allocate(TensorShape.D1(_embDim));
        _residual = gpu.Allocate(TensorShape.D1(_embDim));
        if (hp.UseParallelResidual) _parAttnOut = gpu.Allocate(TensorShape.D1(_embDim));
        _normBuf = gpu.Allocate(TensorShape.D1(_embDim));
        // Sized for the widest layer head_dim so gemma4 per-layer view tensors (256 SWA /
        // 512 global) can carve out the active rows. Identity to _headDim for non-gemma4.
        _q = gpu.Allocate(TensorShape.D1((long)_numHeads * _maxHeadDim));
        _k = gpu.Allocate(TensorShape.D1((long)_numKvHeads * _maxHeadDim));
        _v = gpu.Allocate(TensorShape.D1((long)_numKvHeads * _maxHeadDim));
        _attnOut = gpu.Allocate(TensorShape.D1((long)_numHeads * _maxHeadDim));
        // Match CudaForwardPass: size scratch to the path this model actually uses.
        // MatMul derives row count from output.ElementCount, so a buffer sized
        // max(_intermDim, _expertDim) would make an expert MatMul write _intermDim rows
        // when only _expertDim are valid — the MoE-on-Vulkan garble that's been chased
        // since #2. Pure-MoE and pure-dense models both fall out correctly from this.
        // Sizing is centralized in ComputeFfnScratchDim and enforced by
        // ValidateFfnScratchDim so the MoE-vs-dense distinction can't drift (issue #315).
        int ffnScratchDim = ComputeFfnScratchDim(_isMoE, _intermDim, _expertDim);
        ValidateFfnScratchDim(_isMoE, ffnScratchDim, _intermDim, _expertDim);
        _ffnGate = gpu.Allocate(TensorShape.D1(ffnScratchDim));
        _ffnUp = gpu.Allocate(TensorShape.D1(ffnScratchDim));
        // The shared expert can be wider than the routed experts (qwen2moe: 5632 vs 1408). MatMul derives its
        // row count from the output size, so it needs its own scratch rather than the expert-width one.
        if (_isMoE && _hasSharedExpert && hp.SharedExpertIntermediateDim != ffnScratchDim)
        {
            _shGate = gpu.Allocate(TensorShape.D1(hp.SharedExpertIntermediateDim));
            _shUp = gpu.Allocate(TensorShape.D1(hp.SharedExpertIntermediateDim));
            _shScratchOwned = true;
        }
        else { _shGate = _ffnGate; _shUp = _ffnUp; }
        if (_isMoE && hp.LeadingDenseBlockCount > 0 && _intermDim != ffnScratchDim)
        {
            _dnGate = gpu.Allocate(TensorShape.D1(_intermDim));
            _dnUp = gpu.Allocate(TensorShape.D1(_intermDim));
            _dnScratchOwned = true;
        }
        else { _dnGate = _ffnGate; _dnUp = _ffnUp; }
        _logits = gpu.Allocate(TensorShape.D1(hp.VocabSize));
        _routerLogits = _isMoE ? gpu.Allocate(TensorShape.D1(hp.NumExperts)) : null;
        _moeSharedOut = _isMoE && _hasSharedExpert ? gpu.Allocate(TensorShape.D1(_embDim)) : null;
        _moeExpertOut = _isMoE ? gpu.Allocate(TensorShape.D1(_embDim)) : null;
        _logitsBuf = new float[hp.VocabSize];

        // Allocate VRAM KV cache
        int kvDim = _numKvHeads * _headDim;
        _gpuKCache = new Tensor[hp.NumLayers];
        _gpuVCache = new Tensor[hp.NumLayers];

        if (_tqEnabled)
        {
            // FP32 window: only tqFp32Window positions
            for (int i = 0; i < _residentLayers; i++)
            {
                _gpuKCache[i] = gpu.Allocate(TensorShape.D1((long)_tqFp32Window * kvDim));
                _gpuVCache[i] = gpu.Allocate(TensorShape.D1((long)_tqFp32Window * kvDim));
            }

            // TQ compressed cache: (maxSeqLen - fp32Window) positions
            int maxTqPositions = Math.Max(0, _maxSeqLen - _tqFp32Window);
            long tqBytesPerPos = (long)_numKvHeads * _tqBlockBytes;
            // Allocate as uint buffer (shader accesses via uint[])
            long tqUintsPerLayer = (maxTqPositions * tqBytesPerPos + 3) / 4;
            _gpuTqKCache = new Tensor[hp.NumLayers];
            _gpuTqVCache = new Tensor[hp.NumLayers];
            _gpuSignPatterns = new Tensor[hp.NumLayers];
            for (int i = 0; i < _residentLayers; i++)
            {
                _gpuTqKCache[i] = gpu.Allocate(TensorShape.D1(tqUintsPerLayer));
                _gpuTqVCache[i] = gpu.Allocate(TensorShape.D1(tqUintsPerLayer));
                _gpuSignPatterns[i] = UploadTqSignPatterns(i);
            }

            // Upload TQ constants to VRAM
            var centroids = TurboQuantCodebooks.GetCentroids(tqBits, _headDim).ToArray();
            _gpuCodebook = gpu.Upload(centroids, TensorShape.D1(centroids.Length));

            var boundaries = TurboQuantCodebooks.GetBoundaries(tqBits, _headDim).ToArray();
            _gpuBoundaries = gpu.Upload(boundaries, TensorShape.D1(boundaries.Length));

            _rotatedQ = gpu.Allocate(TensorShape.D1(_numHeads * _headDim));
            _evictK = gpu.Allocate(TensorShape.D1(_numKvHeads * _headDim));
            _evictV = gpu.Allocate(TensorShape.D1(_numKvHeads * _headDim));

        }
        else if (_kvDType == DType.BFloat16 && !_isGemma4)
        {
            // Half-width KV (issue #311): allocate the cache as BFloat16 so byte accounting is
            // honest (2 bytes/elem = the packed-fp16-word byte count). The append/attention
            // shaders bind the buffer as uint[] (2 fp16 per word) regardless of the declared
            // dtype, and index it identically to the fp32 path (no ring modulo).
            // gemma4 needs PER-LAYER geometry, so it falls through to the _isGemma4 branch.
            for (int i = 0; i < _residentLayers; i++)
            {
                _gpuKCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * kvDim), DType.BFloat16);
                _gpuVCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * kvDim), DType.BFloat16);
            }
        }
        else if (_kvDType == DType.Q8_0 && !_isGemma4)
        {
            // Block-quantized KV (issue #325): the cache holds ggml block_q8_0 (34 bytes per 32
            // elements). Vulkan's Allocate(shape, DType) computes bytes via BytesPerElement, which
            // THROWS for quantized dtypes, so allocate a raw uint-word buffer sized to the exact
            // q8_0 byte count (rounded up to whole words). The append/attention shaders bind it as
            // uint[] and index it by block regardless of the declared dtype — same pattern as bf16.
            // gemma4 needs PER-LAYER geometry, so it falls through to the _isGemma4 branch.
            long q8Bytes = DTypeInfo.ByteSize((long)_maxSeqLen * kvDim, DType.Q8_0); // (count/32)*34
            long words = (q8Bytes + 3) / 4;
            for (int i = 0; i < _residentLayers; i++)
            {
                _gpuKCache[i] = gpu.Allocate(TensorShape.D1(words));
                _gpuVCache[i] = gpu.Allocate(TensorShape.D1(words));
            }
        }
        else if (_isGemma4)
        {
            // Gemma 4: per-layer KV geometry (8 GQA on SWA at head_dim 256, 1 MQA on global at
            // head_dim 512). The Vulkan KvAppend shader has NO ring modulo, so EVERY layer —
            // SWA included — is allocated at FULL context (more VRAM than CUDA's SWA ring, but
            // correct). Shared-KV tail layers (issue #351) ALIAS their source layer's K/V handles
            // instead of allocating: the GGUF puts shared layers after their source, so the
            // source is already allocated (ascending i). Mirrors FillKvCacheArrays.
            //
            // Narrowed KV (issue #351 Phase 2): each owning layer is allocated in the active KV
            // dtype using its OWN per-layer kvDim (bf16 fp16-packed, q8_0 block_q8_0, else fp32).
            // For E4B the per-layer kvDim is 512 (SWA, head_dim 256) or 1024 (global, head_dim
            // 512) — both even (bf16 ✓) and multiples of 32 (q8_0 blocks align to row boundaries
            // ✓). The ctor guards above validate the scalar model max dims (hp.HeadDim); the
            // per-layer SWA/global dims are validated explicitly below so a future gemma variant
            // with an odd SWA head_dim or a per-layer kvDim not divisible by 32 fails loud rather
            // than mis-storing. Aliased layers copy the source handle regardless of dtype.
            for (int i = 0; i < _residentLayers; i++)
            {
                int kvSrc = hp.KvSourceLayer is { } ksl ? ksl[i] : -1;
                if (kvSrc >= 0)
                {
                    if (kvSrc >= i)
                        throw new NotSupportedException(
                            $"KvSourceLayer[{i}]={kvSrc} is a forward reference (>= {i}); shared-KV " +
                            "source layers must precede the layers that alias them.");
                    _gpuKCache[i] = _gpuKCache[kvSrc];
                    _gpuVCache[i] = _gpuVCache[kvSrc];
                    _kvAliasedLayers.Add(i);
                    continue;
                }
                int layerHd = hp.LayerHeadDim![i];
                int layerKv = hp.LayerKvHeads is { } lkv ? lkv[i] : _numKvHeads;
                long layerKvDim = (long)layerKv * layerHd;
                if (_kvDType == DType.BFloat16)
                {
                    if ((layerHd & 1) != 0)
                        throw new NotSupportedException(
                            $"bf16 KV requires an even per-layer head dimension; layer {i} has {layerHd}. " +
                            "Use fp32 KV (issue #324).");
                    _gpuKCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * layerKvDim), DType.BFloat16);
                    _gpuVCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * layerKvDim), DType.BFloat16);
                }
                else if (_kvDType == DType.Q8_0)
                {
                    if ((layerKvDim & 31) != 0)
                        throw new NotSupportedException(
                            $"q8_0 KV requires per-layer kvDim % 32 == 0; layer {i} has {layerKv}*{layerHd}. " +
                            "Use fp32 or bf16 (issue #325).");
                    long layerQ8Bytes = DTypeInfo.ByteSize((long)_maxSeqLen * layerKvDim, DType.Q8_0);
                    long layerWords = (layerQ8Bytes + 3) / 4;
                    _gpuKCache[i] = gpu.Allocate(TensorShape.D1(layerWords));
                    _gpuVCache[i] = gpu.Allocate(TensorShape.D1(layerWords));
                }
                else // fp32
                {
                    _gpuKCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * layerKvDim));
                    _gpuVCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * layerKvDim));
                }
            }
        }
        else
        {
            // Full FP32 cache: [maxSeqLen, kvDim] per layer
            for (int i = 0; i < _residentLayers; i++)
            {
                _gpuKCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * kvDim));
                _gpuVCache[i] = gpu.Allocate(TensorShape.D1((long)_maxSeqLen * kvDim));
            }
        }

        // Both TQ and FP32 attention shaders spill softmax scores to VRAM once the
        // live context exceeds the 4096-slot shared-memory fast path. Vulkan still
        // requires the descriptor bound on the fast path, so a 1-float placeholder
        // is sufficient when _maxSeqLen ≤ 4096.
        {
            long scratchElems = _maxSeqLen > 4096 ? (long)_numHeads * _maxSeqLen : 1L;
            _attnScoresScratch = gpu.Allocate(TensorShape.D1(scratchElems));
        }

        // Flash-decoding split-KV partial buffers (issue #312), allocated ONLY when the opt-in
        // gate is set, the context exceeds the 4096-slot shared-memory fast path, and the split
        // count fits the combine shader's 256-split shared array (CHUNK=512 ⇒ maxSplits =
        // ceil(maxSeqLen/512); the combine's sh_scale[256] caps it at 256). Otherwise we leave
        // these null and the decode falls back to the spill path. headDim%32==0 is also required
        // at dispatch time (the gate below) but does not affect buffer sizing.
        // maxSplits <= 256 (combine shader bound) ⇔ maxSeqLen <= 65536 at CHUNK=256; bound it
        // directly so the split-count math can't overflow on a pathological ctx. NOTE: CHUNK is
        // duplicated between the three AttentionSplitKvPartial* shaders (const uint CHUNK /
        // sk_scores[CHUNK]), the nSplits formulas in VulkanBackend, and this sizing — all four must
        // move together.
        if (_splitKvEnabled && _maxSeqLen > SplitKvMinPosition && _maxSeqLen <= (int)VulkanBackend.SplitKvMaxSeqLen)
        {
            int maxSplits = (_maxSeqLen + (int)VulkanBackend.SplitKvChunk - 1) / (int)VulkanBackend.SplitKvChunk;
            _splitKvPartialO = gpu.Allocate(TensorShape.D1((long)_numHeads * maxSplits * _maxHeadDim));
            _splitKvPartialMeta = gpu.Allocate(TensorShape.D1((long)_numHeads * maxSplits * 2));
        }

        // Upload all weights to VRAM
        int L = hp.NumLayers;
        _wAttnNorm = new Tensor[L]; _wFfnNorm = new Tensor[L];
        _wq = new Tensor[L]; _wk = new Tensor[L]; _wv = new Tensor[L]; _wo = new Tensor[L];
        _wGate = new Tensor[L]; _wUp = new Tensor[L]; _wDown = new Tensor[L];
        _wGateInp = _isMoE ? new Tensor[L] : null;
        _wGateExps = _isMoE ? new Tensor[L][] : null;
        _wUpExps = _isMoE ? new Tensor[L][] : null;
        _wDownExps = _isMoE ? new Tensor[L][] : null;
        _wGateShexp = _isMoE && _hasSharedExpert ? new Tensor[L] : null;
        _wUpShexp = _isMoE && _hasSharedExpert ? new Tensor[L] : null;
        _wDownShexp = _isMoE && _hasSharedExpert ? new Tensor[L] : null;

        _hasAttnBias = hp.HasAttnBias;
        _hasAttnOutputBias = hp.HasAttnOutputBias;
        if (_hasAttnBias)
        {
            _bq = new Tensor[L]; _bk = new Tensor[L];
            _bv = new Tensor[L]; _bo = new Tensor[L];
        }

        _hasQkNorm = hp.HasQkNorm;
        if (_hasQkNorm)
        {
            _wqNorm = new Tensor[L]; _wkNorm = new Tensor[L];
        }

        // Sandwich norm (post-attention / post-ffw RmsNorm, applied BEFORE the residual add):
        // real on Gemma 2/3 as well as Gemma 4, not gemma4-exclusive. Previously gated on
        // _isGemma4, so these tensors were never uploaded for Gemma 3 (which sets
        // HasPostAttnNorm/HasPostFfwNorm but has LayerHeadDim == null, so _isGemma4 is false) —
        // RunStandardLayers then silently skipped both norms entirely, which is why Gemma 3's
        // GPU/Vulkan output was still gibberish after fixing the embedding-scale/SWA gaps.
        if (hp.HasPostAttnNorm) _wPostAttnNorm = new Tensor[L];
        if (hp.AttentionOutputGate)
        {
            _wAttnGate = new Tensor[L];
            _attnGateBuf = gpu.Allocate(TensorShape.D1((long)_numHeads * _maxHeadDim));
        }
        if (hp.HasPostFfwNorm) _wPostFfwNorm = new Tensor[L];
        // Gemma 4 only: per-layer scalar output gain and gemma4's own per-head Q/K norm arrays
        // (kept separate from the generic _wqNorm/_wkNorm above so the per-layer-head_dim
        // HeadNorm dims stay unambiguous).
        if (_isGemma4)
        {
            if (hp.HasLayerOutputScale) _layerOutputScale = new float[L];
            if (_hasQkNorm) { _wQNormG4 = new Tensor[L]; _wKNormG4 = new Tensor[L]; }
        }

        // Gemma 4 PLE (issue #351): GPU-resident weight arrays. The big per_layer_token_embd
        // table stays CPU-resident (loaded below); these are the small per-layer projections.
        _hasPle = _isGemma4 && hp.HasPerLayerTokenEmbd;
        if (_hasPle)
        {
            if (model.FindTensor("per_layer_token_embd.weight") is null
                || model.FindTensor("per_layer_model_proj.weight") is null
                || model.FindTensor("per_layer_proj_norm.weight") is null)
            {
                throw new InvalidOperationException(
                    "ModelHyperparams.HasPerLayerTokenEmbd is true but one or more PLE tensors " +
                    "(per_layer_token_embd / per_layer_model_proj / per_layer_proj_norm) are missing.");
            }
            _pleWidth = hp.PerLayerEmbeddingWidth;
            _gpuInpGate = new Tensor[L];
            _gpuPleProj = new Tensor[L];
            _gpuPlePostNorm = new Tensor[L];
        }

        Console.Error.Write($"[GpuForwardPass] Uploading {_residentLayers} layers to VRAM...");
        for (int i = 0; i < _residentLayers; i++)
        {
            // Gemma 4 shared-KV tail layers (issue #351): no own attn_k/attn_v/attn_k_norm —
            // they reuse the source layer's projections + aliased K/V pages (skip the lookups so
            // missing-tensor errors don't fire). attn_q / attn_q_norm are ALWAYS present (shared
            // layers still compute Q). Mirrors the CUDA upload probe.
            bool kvShared = hp.KvSourceLayer is { } ksl && ksl[i] >= 0;

            _wAttnNorm[i] = UploadWeight($"blk.{i}.attn_norm.weight");
            bool fusedQkv = model.FindTensor($"blk.{i}.attn_qkv.weight") is not null;
            if (fusedQkv)
            {
                // Phi-3 / GPT-NeoX style fused projection: Q rows, then K rows, then V rows.
                int qRows = _numHeads * _headDim, kvRows = _numKvHeads * _headDim;
                _wq[i] = UploadWeightRows($"blk.{i}.attn_qkv.weight", 0, qRows);
                _wk[i] = UploadWeightRows($"blk.{i}.attn_qkv.weight", qRows, kvRows);
                _wv[i] = UploadWeightRows($"blk.{i}.attn_qkv.weight", qRows + kvRows, kvRows);
            }
            else
                _wq[i] = UploadWeight($"blk.{i}.attn_q.weight");
            if (!kvShared && !fusedQkv)
            {
                _wk[i] = UploadWeight($"blk.{i}.attn_k.weight");
                // Gemma 4 12B global layers omit attn_v (attention_k_eq_v): V reuses the raw K
                // projection — leave _wv[i] null and copy K→V at runtime. All other models always
                // carry attn_v. Mirrors the CUDA upload probe.
                if (!_isGemma4 || model.FindTensor($"blk.{i}.attn_v.weight") is not null)
                    _wv[i] = UploadWeight($"blk.{i}.attn_v.weight");
            }
            _wo[i] = UploadWeight($"blk.{i}.attn_output.weight");
            // Falcon-7B (and gpt-oss's real GGUF export) have no ffn_norm tensor at all — reuse
            // the block's attn_norm, mirroring ForwardPass.cs's identical CPU-path fallback
            // (ForwardPass.cs:652) rather than hard-crashing on a genuinely absent tensor.
            _wFfnNorm[i] = model.FindTensor($"blk.{i}.ffn_norm.weight") is not null
                ? UploadWeight($"blk.{i}.ffn_norm.weight")
                : hp.PostAttnNormIsFfnNorm && model.FindTensor($"blk.{i}.post_attention_norm.weight") is not null
                    ? UploadWeight($"blk.{i}.post_attention_norm.weight")   // glm4moe names its pre-FFN norm this way
                    : _wAttnNorm[i];

            if (_hasPle)
            {
                _gpuInpGate![i] = UploadWeight($"blk.{i}.inp_gate.weight");
                _gpuPleProj![i] = UploadWeight($"blk.{i}.proj.weight");
                _gpuPlePostNorm![i] = UploadWeight($"blk.{i}.post_norm.weight");
            }

            if (_wPostAttnNorm is not null)
                _wPostAttnNorm[i] = UploadWeight($"blk.{i}.post_attention_norm.weight");
            if (_wPostFfwNorm is not null)
                _wPostFfwNorm[i] = UploadWeight($"blk.{i}.post_ffw_norm.weight");
            if (_wAttnGate is not null)
                _wAttnGate[i] = UploadWeight($"blk.{i}.attn_gate.weight");

            if (_isGemma4)
            {
                if (_layerOutputScale is not null)
                    _layerOutputScale[i] = LoadScalarF32($"blk.{i}.layer_output_scale.weight");
            }
            if (IsMoeLayer(i))
            {
                _wGateInp![i] = UploadWeight($"blk.{i}.ffn_gate_inp.weight");
                if (_expProbsB is not null && model.FindTensor($"blk.{i}.exp_probs_b.bias") is { } epb && epb.DType == DType.Float32)
                    _expProbsB[i] = MemoryMarshal.Cast<byte, float>(model.GetTensorData(epb)).Slice(0, hp.NumExperts).ToArray();
                _wGateExps![i] = UploadExpertWeights($"blk.{i}.ffn_gate_exps.weight", _expertDim, _embDim, hp.NumExperts);
                _wUpExps![i] = UploadExpertWeights($"blk.{i}.ffn_up_exps.weight", _expertDim, _embDim, hp.NumExperts);
                _wDownExps![i] = UploadExpertWeights($"blk.{i}.ffn_down_exps.weight", _embDim, _expertDim, hp.NumExperts);
                if (_hasSharedExpert)
                {
                    _wGateShexp![i] = UploadWeight($"blk.{i}.ffn_gate_shexp.weight");
                    _wUpShexp![i] = UploadWeight($"blk.{i}.ffn_up_shexp.weight");
                    _wDownShexp![i] = UploadWeight($"blk.{i}.ffn_down_shexp.weight");
                    if (model.FindTensor($"blk.{i}.ffn_gate_inp_shexp.weight") is not null)
                    {
                        _wGateInpShexp ??= new Tensor[L];
                        _wGateInpShexp[i] = UploadWeight($"blk.{i}.ffn_gate_inp_shexp.weight");
                        _shexpGateLogit ??= gpu.Allocate(TensorShape.D1(1));
                        _shexpGateBuf ??= new float[1];
                    }
                }
            }
            else
            {
                if (model.FindTensor($"blk.{i}.ffn_gate.weight") is null
                    && model.FindTensor($"blk.{i}.ffn_up.weight") is { } upInfo
                    && upInfo.Dimensions[^1] == 2L * _intermDim)
                {
                    // Fused gate+up (Phi-3, GLM4): first half of the rows is the gate
                    // (SiLU'd), second half the up projection — same split as ForwardPass.
                    _wGate[i] = UploadWeightRows($"blk.{i}.ffn_up.weight", 0, _intermDim);
                    _wUp[i] = UploadWeightRows($"blk.{i}.ffn_up.weight", _intermDim, _intermDim);
                }
                else if (model.FindTensor($"blk.{i}.ffn_gate.weight") is null)
                {
                    // Non-gated MLP (GPT-2 / StarCoder2 / GPT-NeoX): no gate projection.
                    _gatelessFfn = true;
                    _wGate[i] = null!;
                    _wUp[i] = UploadWeight($"blk.{i}.ffn_up.weight");
                }
                else
                {
                    _wGate[i] = UploadWeight($"blk.{i}.ffn_gate.weight");
                    _wUp[i] = UploadWeight($"blk.{i}.ffn_up.weight");
                }
                _wDown[i] = UploadWeight($"blk.{i}.ffn_down.weight");
            }

            if (_hasAttnBias && model.FindTensor($"blk.{i}.attn_qkv.bias") is not null)
            {
                int qRows = _numHeads * _headDim, kvRows = _numKvHeads * _headDim;
                _bq![i] = UploadWeightRows($"blk.{i}.attn_qkv.bias", 0, qRows);
                _bk![i] = UploadWeightRows($"blk.{i}.attn_qkv.bias", qRows, kvRows);
                _bv![i] = UploadWeightRows($"blk.{i}.attn_qkv.bias", qRows + kvRows, kvRows);
                if (_hasAttnOutputBias)
                    _bo![i] = UploadWeight($"blk.{i}.attn_output.bias");
            }
            else if (_hasAttnBias)
            {
                _bq![i] = UploadWeight($"blk.{i}.attn_q.bias");
                // Shared-KV layers carry no K/V bias (no K/V projection). E4B has no attn bias
                // at all, but guard for safety so a future biased shared-KV GGUF doesn't fault.
                if (!kvShared)
                {
                    _bk![i] = UploadWeight($"blk.{i}.attn_k.bias");
                    _bv![i] = UploadWeight($"blk.{i}.attn_v.bias");
                }
                if (_hasAttnOutputBias)
                    _bo![i] = UploadWeight($"blk.{i}.attn_output.bias");
            }

            if (_hasQkNorm && !_hp.UseL2QkNorm)
            {
                if (_isGemma4)
                {
                    // Gemma 4 has per-head Q/K norm too, but the weight is [layerHd] so it lives in
                    // a separate array indexed at the layer's head_dim (256 SWA / 512 global).
                    // Shared-KV layers compute Q (q_norm present) but not K (k_norm absent).
                    _wQNormG4![i] = UploadWeight($"blk.{i}.attn_q_norm.weight");
                    if (!kvShared)
                        _wKNormG4![i] = UploadWeight($"blk.{i}.attn_k_norm.weight");
                }
                else
                {
                    _wqNorm![i] = UploadWeight($"blk.{i}.attn_q_norm.weight");
                    _wkNorm![i] = UploadWeight($"blk.{i}.attn_k_norm.weight");
                }
            }

            Console.Error.Write(".");
        }
        // Upload embedding table to VRAM — keep raw-quantized for Q4_K/Q6_K to save VRAM
        // (the F32 dequant of a [3840, 262144] Q6_K table would burn ~4 GB; raw stays ~787 MiB).
        Console.Error.Write(" emb...");
        var embInfo = model.FindTensor("token_embd.weight")!.Value;
        if (embInfo.DType is DType.Q4_K or DType.Q6_K)
        {
            // Upload raw quantized bytes (reinterpret as uint32 for storage buffer)
            var embData = model.GetTensorData(embInfo);
            int floatCount = embData.Length / 4;
            var raw = new float[floatCount];
            embData.CopyTo(MemoryMarshal.AsBytes(raw.AsSpan()));
            _gpuEmbedding = gpu.Upload(raw, TensorShape.D1(floatCount));
            _embDType = embInfo.DType;
            _weightDTypes[_gpuEmbedding.Handle] = embInfo.DType;
        }
        else if (embInfo.DType is not DType.Float32 && embInfo.ElementCount * sizeof(float) > (1L << 30)
                 && !_isGemma4 && model.FindTensor("output.weight") is not null)
        {
            // e.g. a 151552 x 4096 Q2_K table is 2.5 GB as F32: too big for one device buffer here. The output projection is a separate
            // tensor, so nothing else reads this table on the GPU; look rows up on the CPU (EmbedToken) like the hybrid does.
            _embOnCpu = true;
            _gpuEmbedding = gpu.Allocate(TensorShape.D1(1));   // placeholder so the shared Free / handle comparisons stay valid
            _embDType = embInfo.DType;
        }
        else
        {
            // Small vocab or F32: dequantize to F32
            var embData = model.GetTensorData(embInfo);
            var embF32 = new float[(int)embInfo.ElementCount];
            Dequantize.ToFloat32(embData, embF32, embInfo.DType, embInfo.ElementCount);
            _gpuEmbedding = gpu.Upload(embF32, TensorShape.D1(embF32.Length));
            _embDType = DType.Float32;
            _weightDTypes[_gpuEmbedding.Handle] = DType.Float32;
        }

        _wOutputNorm = UploadWeight("output_norm.weight");
        _rmsNormBias = hp.HasNormBias && !hp.UsesLayerNorm;   // phimoe: RMSNorm, then + bias
        if (hp.UsesLayerNorm || _rmsNormBias)
        {
            if (hp.UsesLayerNorm) _zeroEmbBias = _gpu.Upload(new float[_embDim], TensorShape.D1(_embDim));
            if (model.FindTensor("output_norm.bias") is not null) _bOutputNorm = UploadWeight("output_norm.bias");
            if (model.FindTensor("blk.0.attn_norm.bias") is not null)
            {
                _bAttnNorm = new Tensor[L];
                for (int i = 0; i < _residentLayers; i++) _bAttnNorm[i] = UploadWeight($"blk.{i}.attn_norm.bias");
            }
            if (model.FindTensor("blk.0.ffn_norm.bias") is not null)
            {
                _bFfnNorm = new Tensor[L];
                for (int i = 0; i < _residentLayers; i++) _bFfnNorm[i] = UploadWeight($"blk.{i}.ffn_norm.bias");
            }
        }
        _xielu = hp.XieluAlphaN is not null;
        if (!_isMoE && model.FindTensor("blk.0.ffn_up.bias") is not null)
        {
            _bFfnUp = new Tensor[L];
            _bFfnDown = new Tensor[L];
            for (int i = 0; i < _residentLayers; i++)
            {
                _bFfnUp[i] = UploadWeight($"blk.{i}.ffn_up.bias");
                _bFfnDown[i] = UploadWeight($"blk.{i}.ffn_down.bias");
            }
        }
        if (model.FindTensor("position_embd.weight") is { } posInfo)
        {
            // GPT-2: ctx_train x embDim, small (1024 x 768 for gpt2-small) — dequantize once.
            int rows = (int)(posInfo.ElementCount / _embDim);
            var table = new float[(long)rows * _embDim];
            Dequantize.ToFloat32(model.GetTensorData(posInfo), table, posInfo.DType, table.Length);
            _gpuPosEmbd = _gpu.Upload(table, TensorShape.D1(table.Length));
            _posRow = _gpu.Upload(new float[_embDim], TensorShape.D1(_embDim));
        }
        _partialRope = hp.RopeDim > 0 && hp.RopeDim < _headDim;
        if (hp.RopeSections is { Count: > 0 })
        {
            if (!hp.IsNeoxRope || _partialRope)
                throw new NotSupportedException("M-RoPE on Vulkan is implemented for full NEOX RoPE only.");
            _mropePairPosHost = new float[_headDim / 2];
            _mropePairPos = _gpu.Upload(_mropePairPosHost, TensorShape.D1(_mropePairPosHost.Length));
        }
        if (hp.NumDeepstack > 0)
        {
            _deepstack = new Tensor[hp.NumDeepstack];
            for (int i = 0; i < _deepstack.Length; i++)
                _deepstack[i] = _gpu.Upload(new float[_embDim], TensorShape.D1(_embDim));
        }
        _wOutput = model.FindTensor("output.weight") is not null
            ? UploadWeight("output.weight")
            : _gpuEmbedding;
        if (model.FindTensor("output.bias") is GgufTensorInfo ob && ob.DType == DType.Float32 && ob.ElementCount == hp.VocabSize)
            _bOutput = UploadWeight("output.bias");

        // Gemma 4: optional `rope_freqs.weight` (size = maxHeadDim/2) masks the global-layer RoPE
        // high-frequency tail (~identity for long context). CPU bakes this into its precomputed
        // RoPE table; here it's applied live via RoPEWithFactors on non-SWA layers. Uploaded as a
        // plain F32 tensor (matches CUDA's UploadWeight + RoPEWithFactors path).
        if (_isGemma4
            && model.FindTensor("rope_freqs.weight") is GgufTensorInfo rfInfo
            && rfInfo.DType == DType.Float32
            && rfInfo.ElementCount == _maxHeadDim / 2)
        {
            _gpuRopeFreqs = UploadWeight("rope_freqs.weight");
        }
        else if (!_isGemma4)
        {
            string? factorsName = null;
            if (model.FindTensor("rope_freqs.weight") is GgufTensorInfo rf && rf.DType == DType.Float32
                && rf.ElementCount == _headDim / 2)
                factorsName = "rope_freqs.weight";
            else
            {
                bool useLong = hp.RopeYarnOrigCtxLen > 0 && _maxSeqLen > hp.RopeYarnOrigCtxLen;
                string name = useLong ? "rope_factors_long.weight" : "rope_factors_short.weight";
                if (model.FindTensor(name) is GgufTensorInfo lr && lr.DType == DType.Float32
                    && lr.ElementCount == _headDim / 2)
                    factorsName = name;
            }
            if (factorsName is not null)
            {
                _ropeFactors = UploadWeight(factorsName);
                _ropeMscale = hp.RopeAttnFactor;
            }
        }

        // Gemma 4 PLE (issue #351): the big per_layer_token_embd table stays CPU-resident (mmap;
        // gathered + dequant'd one row per token), while per_layer_model_proj / per_layer_proj_norm
        // are uploaded to VRAM (UploadWeight keeps raw or dequants per dtype). Per-token GPU scratch
        // is allocated here. Mirrors CudaForwardPass's PLE ctor wiring.
        if (_hasPle)
        {
            int stackedDim = L * _pleWidth;
            _pleTokenEmbedInfo = model.FindTensor("per_layer_token_embd.weight")!.Value;
            _gpuPerLayerModelProj = UploadWeight("per_layer_model_proj.weight");
            _gpuPerLayerProjNorm = UploadWeight("per_layer_proj_norm.weight");
            _pleRowHost = new float[stackedDim];
            _gpuPleRow = gpu.Allocate(TensorShape.D1(stackedDim));
            _gpuProjPerLayer = gpu.Allocate(TensorShape.D1(stackedDim));
            _gpuPleSlice = gpu.Allocate(TensorShape.D1(_pleWidth));
            _gpuPleX = gpu.Allocate(TensorShape.D1(_pleWidth));
            _gpuPleY = gpu.Allocate(TensorShape.D1(_embDim));
        }

        // Batched-trunk verify gate (issue #308 PR1c): only when this is a dense model and every
        // trunk matmul weight (Q/K/V/O + gate/up/down per layer, plus the lm-head) is Q4_K or
        // Q6_K — the dtypes MatMulBatched amortizes. Gemma 4 uses ForwardGemma4 (a separate batched
        // path is a later PR) so it never qualifies. Computed here, after all weights are uploaded
        // and _weightDTypes is populated.
        _canBatchedTrunk = ComputeCanBatchedTrunk();

        // The upload staging buffer grew to the largest weight (the F32 output head); nothing uploads that much again.
        gpu.TrimUploadStaging();

        Console.Error.WriteLine(" done.");
    }

    /// <summary>
    /// Determine <see cref="_canBatchedTrunk"/>: dense (non-MoE, non-Gemma-4) with every trunk
    /// matmul weight in {Q4_K, Q6_K}. Reads the per-weight dtype recorded at upload in
    /// <see cref="_weightDTypes"/> (defaulting to Q4_K matches <see cref="GpuMatMul"/>).
    /// </summary>
    private bool ComputeCanBatchedTrunk()
    {
        // MoE (mid-trunk router submit), gemma4 (per-layer dims), and TQ are excluded.
        // QKV/output bias runs batched (row-broadcast add) since 2026-09-26, covered by
        // VulkanArchLogitParityTests on Qwen2.5-3B.
        // L2 QK-norm (HeadNormPure post-RoPE, Llama-4) is excluded EXPLICITLY: the batched trunk
        // has no L2 path (it would silently skip the norm), and the Debug.Assert that guards it is
        // stripped in Release — so don't rely on the L2⟹Llama4⟹MoE coupling, exclude it directly.
        if (_isMoE || _isGemma4 || _hp.UseL2QkNorm || _hp.AttentionOutputGate || _embOnCpu) return false;
        // M-RoPE: the batched trunk applies plain RoPE, which equals M-RoPE only while no image shifts positions (see
        // BatchedTrunkNow) and the sections cover every rotation pair (a 4th, never-rotating section would differ).
        if (_mropePairPos is not null && _hp.RopeSections!.Sum() != _headDim / 2) return false;
        if (_residentLayers < _hp.NumLayers) return false;   // layer split: per-token trunk only

        // Q4_K/Q6_K have the multi-token mat-vec kernels; Path 3 (the tiled quantized GEMM, default) also serves Q3_K and Q5_K, so Q4_K_M-style mixes
        // that include Q5_K (e.g. Q5_K_M files) stay on the batched trunk instead of dropping to the per-token loop (SmolLM2-1.7B Q5_K_M prefilled at
        // 22 tok/s against 235 for Q4_K_M before this).
        bool IsBatchable(Tensor w) =>
            _weightDTypes.GetValueOrDefault(w.Handle, DType.Q4_K) is DType.Q4_K or DType.Q6_K
            || (VulkanMatMulPathConfig.UsePath3 && _weightDTypes.GetValueOrDefault(w.Handle, DType.Q4_K) is DType.Q3_K or DType.Q5_K);

        for (int i = 0; i < _hp.NumLayers; i++)
        {
            if (!IsBatchable(_wq[i]) || !IsBatchable(_wk[i]) || !IsBatchable(_wv[i]) ||
                !IsBatchable(_wo[i]) || (_wGate[i] is not null && !IsBatchable(_wGate[i])) || !IsBatchable(_wUp[i]) ||
                !IsBatchable(_wDown[i]))
                return false;
        }
        return IsBatchable(_wOutput);
    }

    public Engine.KvCache Cache => _kvCache;
    public int KvLength => _kvLength;

    public void ResetCache()
    {
        _mropeImages.Clear();
        _kvLength = 0;
        _tqCompressedLen = 0;
        _fp32WriteIdx = 0;
        _fp32Count = 0;
        _kvEvicted = false; // fresh sequence — standard sequential slot==position layout restored
    }

    /// <inheritdoc/>
    public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0)
    {
        if (tokens is null || tokens.Count == 0)
            throw new ArgumentException("Token list is empty", nameof(tokens));

        int N = tokens.Count;

        // MoE models: a fresh long prompt is prefilled by the CPU batched pass and its K/V handed to the GPU caches
        // (GpuPrefillHandoff.cs); this pass has no batched MoE trunk, only the per-token loop below.
        LastPrefillUsedCpuHandoff = false;
        LastCpuPrefillRefusal = CpuPrefillRefusal(N, startPos);
        if (s_prefillTiming && LastCpuPrefillRefusal is not null) Console.Error.WriteLine($"[gpu-prefill] cpu handoff refused: {LastCpuPrefillRefusal}");
        // Hidden taps are captured only by the per-token loop (CaptureHiddenTap); the CPU handoff and the batched trunk do not record them,
        // so with taps enabled both are skipped and the prompt takes the per-token loop. Batching is a speed path only.
        if (_taps is null && LastCpuPrefillRefusal is null && TryPrefillViaCpuHandoff(tokens, startPos))
            return _logitsBuf;
        if (s_prefillTiming && LastCpuPrefillRefusal is null && _cpuPrefillBroken) Console.Error.WriteLine($"[gpu-prefill] cpu handoff unavailable: {_cpuPrefillBrokenReason}");

        // SnapKV (issue #59) gating: only run eviction when this is a fresh
        // prefill (startPos==0), the effective budget is positive, the prompt
        // is long enough that eviction would actually drop something, and TQ
        // is off (composition with the TQ ring is #60).
        bool snapKvActive = _snapKvEffectiveBudget > 0
                         && startPos == 0
                         && !_tqEnabled
                         && N > _snapKvEffectiveBudget
                         && N > _snapKvCfg.Window;
        int W = 0, wStart = 0;
        if (snapKvActive)
        {
            W = Math.Min(_snapKvCfg.Window, N);
            wStart = N - W;
            EnsureSnapKvCaptureBuffer(W);
        }

        // Weight-amortizing batched prefill: process the prompt in chunks of up to MaxPrefillChunk
        // tokens (the active matmul path's per-dispatch cap — NOT the spec-decode draft length),
        // reading each weight matrix from VRAM once per chunk instead of
        // once per token. The per-token loop below is otherwise the whole cost of GPU prefill — an
        // N-token prompt re-streams every weight N times, which is why GPU prefill measured SLOWER
        // than the CPU path before this existed.
        //
        // Excluded (fall through to the per-token loop):
        //  - !_canBatchedTrunk — MoE / Gemma-4 / QKV bias / L2 QK-norm / non-Q4_K-Q6_K weights.
        //  - TurboQuant — its KV ring bookkeeping breaks the contiguous [startPos, startPos+k)
        //    layout the batched KvAppend writes (same exclusion SupportsBatchVerify makes).
        //  - _kvEvicted — after an eviction physical slot != logical position, so the batched
        //    append's contiguous geometry no longer holds.
        //
        // SnapKV is NOT excluded: the trunk captures the trailing window's post-RoPE queries from
        // _qK itself (see RecordBatchedTrunk). It used to be excluded, which meant every prompt
        // above the SnapKV budget silently took the per-token path — measured at 6.4 vs 51.7 t/s
        // on a 3218-token prompt, an 8x cliff on default CLI settings.
        if (BatchedTrunkNow && !_tqEnabled && !_kvEvicted && N > 1 && _taps is null
            && !DisableBatchedPrefill)
        {
            int cap = MaxPrefillChunk;
            int chunkSize = PrefillChunkTokens <= 0 ? cap : Math.Clamp(PrefillChunkTokens, 1, cap);
            ReadOnlySpan<float> batchedLogits = default;
            // Heap, not stackalloc: the chunk is now the active path's cap rather than a compile-time
            // 16, and a Path 2 tile wide enough to be worth writing would put a stack buffer into
            // four figures. One array per Prefill call is immaterial next to the GPU work.
            int[] chunkBuf = new int[chunkSize];
            var swChunks = System.Diagnostics.Stopwatch.StartNew();
            for (int off = 0; off < N; off += chunkSize)
            {
                int take = Math.Min(chunkSize, N - off);
                bool isLast = off + take >= N;
                Span<int> chunk = chunkBuf[..take];
                for (int i = 0; i < take; i++) chunk[i] = tokens[off + i];
                batchedLogits = PrefillBatchedChunk(chunk, startPos + off, take, wantLogits: isLast,
                    promptBase: off,
                    snapWStart: snapKvActive ? wStart : -1,
                    snapW: snapKvActive ? W : 0);
                if (VulkanMatMulPathConfig.StatsEnabled) Console.WriteLine($"[GpuForwardPass] chunk off={off} take={take}: {swChunks.ElapsedMilliseconds} ms cumulative");
            }

            if (snapKvActive)
                ApplySnapKvEviction(N, W, wStart);

            // STINGRAY_VULKAN_MM_STATS=1: report what the quantized matmul actually streamed.
            // Printed here rather than accumulated across the session because bytes/token is only
            // meaningful against a known token count, and this is where that count is known.
            if (VulkanMatMulPathConfig.StatsEnabled)
            {
                Console.WriteLine($"[GpuForwardPass] prefill N={N} chunk={chunkSize}");
                Console.WriteLine(VulkanMatMulStats.Report(N));
            }

            return batchedLogits;
        }

        ReadOnlySpan<float> logits = default;
        for (int i = 0; i < N; i++)
        {
            // Drive Q-capture for the last W tokens — Forward reads
            // _snapKvCaptureSlot and writes _q into _snapKvQCapture.
            _snapKvCaptureSlot = (snapKvActive && i >= wStart) ? (i - wStart) : -1;
            logits = Forward(tokens[i], startPos + i);
        }
        _snapKvCaptureSlot = -1;

        if (snapKvActive)
            ApplySnapKvEviction(N, W, wStart);

        return logits;
    }

    /// <summary>
    /// SnapKV (issue #59): score the captured trailing-W queries against the
    /// VRAM K cache for every layer (atomicAdd-pooled into a single per-position
    /// accumulator), download the accumulator, pick a keep set, then compact the
    /// GPU K/V rings + the host-side <see cref="_kvCache"/> length bookkeeping.
    /// Called once at the end of a SnapKV-active prefill. Mirrors
    /// <c>CudaForwardPass.ApplySnapKvEviction</c>.
    /// </summary>
    private void ApplySnapKvEviction(int N, int W, int wStart)
    {
        EnsureSnapKvScoreBuffers();
        // Zero only the prompt-prefix slice; the rest of the [maxSeqLen] buffer
        // doesn't participate in scoring and will not be downloaded.
        _gpu.ClearRegion(_snapKvScoreAccum!, 0, N);

        // Record ALL (layer, w) score dispatches into one command buffer and
        // submit once. The CAS-based atomicAdd on _snapKvScoreAccum (binding 2
        // of SnapKvScore) serialises writes globally, so dispatch order doesn't
        // affect the final accumulator. WAR/WAW hazards on the reused _q buffer
        // are handled by RecordBarrier between each (CopyRegion → SnapKvScore)
        // pair and after each SnapKvScore (before the next iter's CopyRegion).
        // For Qwen3-8B (36 × 64 = 2304 dispatches) this collapses ~50 ms of
        // per-submit overhead into a single submission. (Closes #66.)
        int qDim = _numHeads * _headDim;
        _gpu.BeginRecord();
        for (int layer = 0; layer < _hp.NumLayers; layer++)
        {
            for (int w = 0; w < W; w++)
            {
                long srcOffsetElems = ((long)layer * _snapKvQCaptureW + w) * qDim;
                _gpu.RecordComputeCopyRegion(_q, 0,
                    _snapKvQCapture!, srcOffsetElems * sizeof(float),
                    (long)qDim * sizeof(float));
                _gpu.RecordBarrier();

                int qAbsPos = wStart + w;
                _gpu.SnapKvScore(_q, _gpuKCache[layer],
                    _snapKvScoreAccum!, _snapKvScoreScratch!,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                    (uint)N, (uint)qAbsPos, (uint)_maxSeqLen);
                _gpu.RecordBarrier();
            }
        }
        _gpu.EndRecordAndSubmit();

        // Download the prompt-length prefix of the accumulator and pick the keep set.
        var hostScores = new float[N];
        _gpu.Download(_snapKvScoreAccum!, hostScores);

        var selector = new SnapKvSelector(_numHeads, _numKvHeads, _headDim);
        selector.LoadScores(hostScores, N);
        int[] keep = selector.SelectKeepSet(N, _snapKvEffectiveBudget, _snapKvCfg.Recency);
        int K = keep.Length;
        if (K >= N)
        {
            // No actual eviction — leave the GPU ring + bookkeeping alone.
            return;
        }

        // Upload the keep list to device (int32) for the gather kernels.
        ReadOnlySpan<byte> keepBytes = MemoryMarshal.AsBytes(keep.AsSpan());
        var keepDev = _gpu.UploadRaw(keepBytes, TensorShape.D1(K), DType.Int32);
        int kvDim = _numKvHeads * _headDim;
        var stage = _gpu.Allocate(TensorShape.D1((long)K * kvDim));
        try
        {
            long sliceBytes = (long)K * kvDim * sizeof(float);
            _gpu.BeginRecord();
            for (int layer = 0; layer < _hp.NumLayers; layer++)
            {
                // K: gather kept positions into stage, then copy stage back over
                // the cache's [0, K * kvDim) prefix. Same for V. Two-phase to
                // avoid src==dst race (workgroup ordering is undefined).
                _gpu.KvCompact(_gpuKCache[layer], stage, keepDev, (uint)K, (uint)kvDim);
                _gpu.RecordBarrier();
                _gpu.RecordComputeCopyRegion(_gpuKCache[layer], 0, stage, 0, sliceBytes);
                _gpu.RecordBarrier();
                _gpu.KvCompact(_gpuVCache[layer], stage, keepDev, (uint)K, (uint)kvDim);
                _gpu.RecordBarrier();
                _gpu.RecordComputeCopyRegion(_gpuVCache[layer], 0, stage, 0, sliceBytes);
                _gpu.RecordBarrier();
            }
            _gpu.EndRecordAndSubmit();
        }
        finally
        {
            _gpu.Free(stage);
            _gpu.Free(keepDev);
        }

        // Update host-side length bookkeeping. _kvCache is bookkeeping-only on
        // GpuForwardPass — actual data lives in _gpuKCache/_gpuVCache.
        _kvLength = K;
        _kvCache.TruncateTo(K);
        // The compaction broke the logical-position ↔ physical-slot identity, so the
        // contiguous-position assumption BatchVerify (and the future batched matvec) rely on
        // no longer holds. Flip the verify gate off, like CudaForwardPass's _kvEvictedCount.
        _kvEvicted = true;
    }

    private void EnsureSnapKvCaptureBuffer(int W)
    {
        if (_snapKvQCapture is not null && _snapKvQCaptureW >= W) return;
        if (_snapKvQCapture is { } old) _gpu.Free(old);
        int qDim = _numHeads * _headDim;
        long elems = (long)_hp.NumLayers * W * qDim;
        _snapKvQCapture = _gpu.Allocate(TensorShape.D1(elems));
        _snapKvQCaptureW = W;
    }

    private void EnsureSnapKvScoreBuffers()
    {
        if (_snapKvScoreAccum is null)
            _snapKvScoreAccum = _gpu.Allocate(TensorShape.D1(_maxSeqLen));

        // The SnapKvScore kernel only reads/writes scratch when prompt_len > 4096
        // (the shared-memory fast-path cap), but it always *binds* it. When
        // _maxSeqLen ≤ 4096 the kernel never touches scratch, so the 1-float
        // _attnScoresScratch placeholder is sufficient — same convention as
        // Attention / TqAttention. Above the cap, reuse the real attention
        // scratch when sized large enough; otherwise allocate a dedicated buffer.
        // Track ownership so Dispose doesn't double-free the aliased case.
        if (_snapKvScoreScratch is null)
        {
            if (_maxSeqLen <= 4096
                || (_attnScoresScratch.Handle != 0 && _attnScoresScratch.ElementCount >= (long)_numHeads * _maxSeqLen))
            {
                _snapKvScoreScratch = _attnScoresScratch;
                _snapKvScoreScratchOwned = false;
            }
            else
            {
                _snapKvScoreScratch = _gpu.Allocate(TensorShape.D1((long)_numHeads * _maxSeqLen));
                _snapKvScoreScratchOwned = true;
            }
        }
    }

    private static readonly bool DecodeProfile = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_DECODE_PROFILE") == "1";
    private long _profRecTicks, _profSubTicks, _profTokens;

    /// <summary>
    /// Run one token through the transformer on GPU. Returns logits span (downloaded from VRAM).
    /// </summary>
    public ReadOnlySpan<float> Forward(int token, int position)
    {
        // The GPU embedding gather shaders have no bounds check, and the Gemma 4 PLE row gather
        // (BuildPerLayerRowUpload) reads the mmap'd table at token*bytesPerRow on the HOST — an
        // out-of-range token id would OOB-read (a device fault or a host access violation). Guard
        // at the entry, mirroring CudaForwardPass.Forward. Indicates a tokenizer/model mismatch.
        if ((uint)token >= (uint)_hp.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(token), token,
                $"Token id is outside the model vocabulary (0..{_hp.VocabSize - 1}).");

        if (_isGemma4)
            return ForwardGemma4(token, position);

        _deepstackActive = false;
        UploadMRopePairPositions(position);
        if (_embOnCpu) EmbedToken(token);   // before BeginRecord: UploadToExisting owns the transfer command buffer

        // Record ALL dispatches into ONE command buffer
        long profT0 = DecodeProfile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        _gpu.BeginRecord();
        _gpu.TimestampMark("start");

        // Embed token (GPU lookup from cached table — no PCIe transfer)
        DispatchEmbedLookup(token);
        _gpu.RecordBarrier();
        if (_gpuPosEmbd is not null)
        {
            // GPT-2: + learned position row (src/models/gpt2.cpp: inpL = tok_embd + pos_embd).
            _gpu.EmbedLookup(_gpuPosEmbd, _posRow!, (uint)position, (uint)_embDim);
            _gpu.RecordBarrier();
            _gpu.AddInPlace(_hidden, _posRow!);
            _gpu.RecordBarrier();
        }

        // Embedding scale (sqrt(embDim) for every Gemma generation, 1/2/3/4 alike) was only ever
        // applied on the ForwardGemma4 path below — the standard (non-gemma4) path never applied
        // it at all, silently running every non-Gemma4 architecture that sets EmbeddingScale
        // (Gemma 3 in particular) with the token-identity signal permanently under-scaled in the
        // residual stream. Same real bug class as the CPU ForwardPass.Decode.cs fix (which already
        // had this generically) and the ModelGraph.cs gemma3 metadata-parsing gap fixed alongside
        // it (2026-09-02 finding).
        if (_hp.EmbeddingScale != 1f)
        {
            _gpu.ScaleInPlace(_hidden, _hp.EmbeddingScale);
            _gpu.RecordBarrier();
        }

        _gpu.TimestampMark("embed");
        RunStandardLayers(position);

        // Final norm + output projection
        _gpu.RecordBarrier(); // last layer's AddInPlace → final norm
        OutputNormInPlace(_hidden, 1);
        _gpu.RecordBarrier();
        GpuMatMul(_logits, _wOutput, _hidden);
        _gpu.TimestampMark("lm_head");
        AddLogitBias(_logits, 1);

        // Granite/MiniCPM final-logit scale (already carries llama.cpp's 1/f_logit_scale
        // reciprocal — see ModelHyperparams.LogitScale). Mirrors CPU ForwardPass.Decode.cs.
        if (_hp.LogitScale != 1f)
        {
            _gpu.RecordBarrier();
            _gpu.ScaleInPlace(_logits, _hp.LogitScale);
        }

        // Fold the logits download into the main submit: no second command buffer needed.
        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_logits, _logitsBuf.Length);

        long profT1 = DecodeProfile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        _gpu.EndRecordAndSubmit();
        if (VulkanBackend.GpuTimestampsEnabled) AccumulateGpuTimestamps();
        if (DecodeProfile)
        {
            long profT2 = System.Diagnostics.Stopwatch.GetTimestamp();
            _profRecTicks += profT1 - profT0; _profSubTicks += profT2 - profT1;
            if (++_profTokens % 16 == 0)
                Console.Error.WriteLine($"[DecodeProfile] {_profTokens} tokens: {_gpu.DispatchCounter / _profTokens} dispatches/{_gpu.BarrierCounter / _profTokens} barriers per token, record {_profRecTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency / _profTokens:F2} ms/token (CPU), submit+wait {_profSubTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency / _profTokens:F2} ms/token");
        }

        _gpu.ReadFromStaging(_logitsBuf);
        GuardFiniteLogits();
        _kvLength = Math.Max(_kvLength, position + 1);
        return _logitsBuf;
    }

    // Diagnostic (STINGRAY_VULKAN_GPU_TIMESTAMPS=1): per-phase GPU time of the decode recording, summed over the tokens so far
    // and printed every 16 tokens. The marks come from TimestampMark; a phase is the segment that ends at its mark.
    private readonly Dictionary<string, double> _gpuPhaseNs = new();
    private int _gpuPhaseTokens;

    private void AccumulateGpuTimestamps()
    {
        foreach (var (label, ns) in _gpu.LastTimestampSegments)
            _gpuPhaseNs[label] = (_gpuPhaseNs.TryGetValue(label, out double t) ? t : 0.0) + ns;
        if (++_gpuPhaseTokens % 16 != 0) return;
        double total = _gpuPhaseNs.Values.Sum();
        foreach (var kv in _gpuPhaseNs.OrderByDescending(k => k.Value))
            Console.Error.WriteLine(FormattableString.Invariant(
                $"[GpuTimestamps] {_gpuPhaseTokens} tokens: {kv.Key,-12} {kv.Value / _gpuPhaseTokens / 1000.0,9:F1} us/token ({100.0 * kv.Value / total,5:F1}%)"));
        Console.Error.WriteLine(FormattableString.Invariant(
            $"[GpuTimestamps] {_gpuPhaseTokens} tokens: total {total / _gpuPhaseTokens / 1000.0:F1} us/token of GPU time across the marked phases"));
    }

    private void RunStandardLayers(int position)
    {
        int layerEnd = Math.Min(_hp.NumLayers, LayerLimit);
        for (int layer = 0; layer < layerEnd; layer++)
        {
            // Sliding-window attention (Gemma 3, Cohere2, ...): this whole method previously had
            // NO per-layer SWA handling at all — every attention dispatch below hardcoded
            // window: 0u (full causal) and every RoPE call used the single global _hp.RopeTheta,
            // regardless of _hp.IsSwaLayer/_hp.SlidingWindowSize/_ropeThetaSwa. The CPU
            // ForwardPass (ForwardPass.Decode.cs) already reads these generically; this GPU path
            // did not, which is why Gemma 3 (SWA-gated, real local-layer rope theta 10000 vs
            // global 1e6) produced degenerate output on the Vulkan/GPU backend even after fixing
            // the CPU-side ModelGraph.cs gap (embedding scale + SWA metadata parsing) that this
            // path also depends on but wasn't consuming.
            bool isSwa = _hp.IsSwaLayer is { } swaArr && swaArr[layer];
            float layerRopeTheta = isSwa && _ropeThetaSwa > 0f ? _ropeThetaSwa : _hp.RopeTheta;
            uint window = isSwa ? (uint)_hp.SlidingWindowSize : ChunkWindow(layer, position);

            // Deepstack: add this layer's slice of the current multimodal token (ForwardPass.Decode RunTrunk).
            if (_deepstackActive && layer > 0 && _hp.DeepstackMapping![layer] is int dsIdx && dsIdx >= 1)
            {
                _gpu.AddInPlace(_hidden, _deepstack![dsIdx - 1]);
                _gpu.RecordBarrier();
            }

            // Copy hidden → residual + RmsNorm (barrier after both)
            CopyBuffer(_residual, _hidden);
            _gpu.RecordBarrier();

            NormRows(_normBuf, _hidden, _wAttnNorm[layer], _bAttnNorm?[layer], 1);
            _gpu.RecordBarrier();
            _gpu.TimestampMark("attn_norm");

            // Q/K/V all read normBuf (no conflict between them)
            GpuMatMul(_q, _wq[layer], _normBuf);
            GpuMatMul(_k, _wk[layer], _normBuf);
            GpuMatMul(_v, _wv[layer], _normBuf);
            if (_wAttnGate is not null) GpuMatMul(_attnGateBuf!, _wAttnGate[layer], _normBuf);
            _gpu.RecordBarrier(); // Q/K/V done → bias + RoPE
            _gpu.TimestampMark("qkv");

            if (_hasAttnBias)
            {
                _gpu.AddInPlace(_q, _bq![layer]);
                _gpu.AddInPlace(_k, _bk![layer]);
                _gpu.AddInPlace(_v, _bv![layer]);
                _gpu.RecordBarrier();
            }

            // NoPE: skip RoPE for NoPE layers
            {
                bool useRoPE = _hp.NoRopeLayerStep == 0
                    || (layer + 1) % _hp.NoRopeLayerStep != 0;
                // Cohere2 / EXAONE 4: RoPE on sliding-window layers only (NoPE global layers),
                // as ForwardPass.Decode does.
                if (_hp.RopeOnlySwaLayers) useRoPE = useRoPE && isSwa;

                // Ordering (issue #157): RoPE does NOT commute with per-channel-weighted
                // QK-norm (NEOX RoPE mixes channels i and i+d/2, which carry different
                // learned weights), so mirror the CPU ForwardPass / HF Qwen3 / llama.cpp
                // build_qwen3 order exactly:
                //   • weighted QK-norm (Qwen3, …): norm BEFORE RoPE
                //   • L2 QK-norm (Llama-4):        norm AFTER  RoPE (RoPE layers only)
                //   • weighted, QkNormAfterRope (Hunyuan-Dense, Maincoder): AFTER RoPE
                if (_hasQkNorm && !_hp.UseL2QkNorm && !_hp.QkNormAfterRope)
                {
                    QkNorm(_q, _wqNorm![layer], _numHeads);
                    QkNorm(_k, _wkNorm![layer], _numKvHeads);
                    _gpu.RecordBarrier();
                }

                if (useRoPE)
                {
                    // RoPE on Q and K
                    if (_mropePairPos is not null)
                    {
                        // M-RoPE: per-pair (t, h, w) positions uploaded for this token.
                        _gpu.RoPEPairPositions(_q, _headDim, layerRopeTheta, _mropePairPos);
                        _gpu.RoPEPairPositions(_k, _headDim, layerRopeTheta, _mropePairPos);
                    }
                    else if (_partialRope)
                    {
                        // StableLM / GPT-NeoX: rotate only the first rope.dimension_count dims.
                        _gpu.RoPEPartial(_q, position, _headDim, _hp.RopeDim, layerRopeTheta, neox: true);
                        _gpu.RoPEPartial(_k, position, _headDim, _hp.RopeDim, layerRopeTheta, neox: true);
                    }
                    else if (_ropeFactors is not null)
                    {
                        _gpu.RoPEFactorsBatched(_q, position, _headDim, _numHeads, 1, layerRopeTheta, _hp.IsNeoxRope, _ropeFactors, _ropeMscale);
                        _gpu.RoPEFactorsBatched(_k, position, _headDim, _numKvHeads, 1, layerRopeTheta, _hp.IsNeoxRope, _ropeFactors, _ropeMscale);
                    }
                    else
                    {
                        _gpu.RoPE(_q, position, _headDim, layerRopeTheta, _hp.IsNeoxRope);
                        _gpu.RoPE(_k, position, _headDim, layerRopeTheta, _hp.IsNeoxRope);
                    }
                    _gpu.RecordBarrier();
                }
                else if (_hp.AttnTempScale != 0f)
                {
                    // Llama 4 attention temperature tuning on the NoPE layers.
                    _gpu.ScaleInPlace(_q, _hp.AttnTempFactor(position));
                    _gpu.RecordBarrier();
                }

                if (_hasQkNorm && !_hp.UseL2QkNorm && _hp.QkNormAfterRope)
                {
                    QkNorm(_q, _wqNorm![layer], _numHeads);
                    QkNorm(_k, _wkNorm![layer], _numKvHeads);
                    _gpu.RecordBarrier();
                }

                // L2 QK-norm (Llama-4): pure RMS norm without learned weights, after RoPE,
                // only on RoPE layers per llama.cpp.
                if (_hasQkNorm && _hp.UseL2QkNorm && useRoPE)
                {
                    _gpu.HeadNormPure(_q, (uint)_numHeads, (uint)_headDim, _hp.RmsNormEps);
                    _gpu.HeadNormPure(_k, (uint)_numKvHeads, (uint)_headDim, _hp.RmsNormEps);
                    _gpu.RecordBarrier();
                }
            }

            // SnapKV (issue #59): capture the post-RoPE / post-Q-norm query for
            // this (layer, token) into the scoring ring. Gated by the Prefill
            // wrapper — outside that path _snapKvCaptureSlot stays -1 and we skip.
            // Every layer here is an attention layer, so no per-layer-type filter.
            if (_snapKvCaptureSlot >= 0 && _snapKvQCapture is { } capBuf)
            {
                int qDim = _numHeads * _headDim;
                long dstOffsetElems = ((long)layer * _snapKvQCaptureW + _snapKvCaptureSlot) * qDim;
                _gpu.RecordComputeCopyRegion(capBuf, dstOffsetElems * sizeof(float),
                                             _q, 0, (long)qDim * sizeof(float));
                _gpu.RecordBarrier();
            }

            // AttentionScaleOverride (Granite, etc.): the attention shaders below hardcode
            // score /= sqrt(head_dim). CPU (ForwardPass.Attention.cs) reads
            // _hp.AttentionScaleOverride in place of 1/sqrt(head_dim) when it's set (e.g. Granite
            // 3.3-2B's 1/64 instead of the generic 1/sqrt(64)=0.125). There's no separate override
            // knob on the GPU dispatches, so — same trick as the Gemma 4 attn_scale=1.0 case below
            // (RunGemma4Layers) — pre-scale Q by (AttentionScaleOverride * sqrt(head_dim)) so the
            // shader's own 1/sqrt(head_dim) cancels down to exactly AttentionScaleOverride.
            if (_hp.AttentionScaleOverride != 0f)
            {
                _gpu.ScaleInPlace(_q, _hp.AttentionScaleOverride * MathF.Sqrt(_headDim));
                _gpu.RecordBarrier();
            }
            // KV append reads K/V (with or without RoPE)

            if (_tqEnabled)
            {
                int kvDimLocal = _numKvHeads * _headDim;
                long rowBytes = (long)kvDimLocal * sizeof(float);

                // If FP32 window is full, compress the oldest entry before overwriting
                if (_fp32Count >= _tqFp32Window)
                {
                    // Copy oldest FP32 row (at _fp32WriteIdx) to evict buffers
                    CopyBufferRegion(_evictK!, 0, _gpuKCache[layer], (long)_fp32WriteIdx * rowBytes, rowBytes);
                    CopyBufferRegion(_evictV!, 0, _gpuVCache[layer], (long)_fp32WriteIdx * rowBytes, rowBytes);
                    _gpu.RecordBarrier();

                    // Compress evicted entry into TQ cache
                    _gpu.TqKvAppend(_evictK!, _evictV!, _gpuTqKCache![layer], _gpuTqVCache![layer],
                        _gpuSignPatterns![layer], _gpuCodebook!, _gpuBoundaries!,
                        (uint)kvDimLocal, (uint)_headDim, (uint)_tqCompressedLen,
                        (uint)_maxSeqLen, (uint)_numKvHeads, (uint)_tqBlockBytes);
                    _gpu.RecordBarrier();
                }

                // Write new K/V into FP32 ring buffer at _fp32WriteIdx
                _gpu.KvAppend(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                    (uint)kvDimLocal, (uint)_fp32WriteIdx, (uint)_tqFp32Window);
                _gpu.RecordBarrier();

                // Rotate query for TQ attention
                _gpu.TqRotateQuery(_q, _rotatedQ!, _gpuSignPatterns![layer],
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim);
                _gpu.RecordBarrier();

                // TQ Attention: handles both compressed and FP32 regions
                uint fp32SeqLen = (uint)Math.Min(_fp32Count + 1, _tqFp32Window);
                _gpu.TqAttention(_q, _rotatedQ!, _gpuTqKCache![layer], _gpuTqVCache![layer],
                    _gpuKCache[layer], _gpuVCache[layer], _attnOut, _gpuCodebook!,
                    _gpuSignPatterns![layer], _attnScoresScratch!,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                    (uint)_tqCompressedLen, fp32SeqLen, (uint)_maxSeqLen, (uint)_tqBlockBytes);
            }
            else if (_kvDType == DType.BFloat16)
            {
                // Half-width KV (issue #311): same args as the fp32 path; the bf16 shaders
                // store/read the cache as fp16-packed uint[] but index it identically.
                _gpu.KvAppendBf16(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                    (uint)(_numKvHeads * _headDim), (uint)position, (uint)_maxSeqLen);
                _gpu.RecordBarrier();

                // Flash-decoding split-KV (issue #332): bf16 cache, same gate as the fp32 path
                // (#312). Below it / split-disabled / headDim%32!=0 runs the byte-identical
                // single-workgroup bf16 spill path. The combine pass is dtype-agnostic.
                if (UseSplitKvDecodeQuantKv(position))
                {
                    AttentionSplitKvQuantKv(1, _q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                        _splitKvPartialO!, _splitKvPartialMeta!,
                        (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                        (uint)(position + 1), (uint)_maxSeqLen, window: window);
                }
                else
                {
                    _gpu.AttentionBf16(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                        _attnScoresScratch,
                        (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                        (uint)(position + 1), (uint)_maxSeqLen, window: window);
                }
            }
            else if (_kvDType == DType.Q8_0)
            {
                // Block-quantized KV (issue #325): same args as the fp32/bf16 paths; the q8_0
                // shaders quantize/dequantize the cache (block_q8_0) but index it identically.
                _gpu.KvAppendQ8_0(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                    (uint)(_numKvHeads * _headDim), (uint)position, (uint)_maxSeqLen);
                _gpu.RecordBarrier();

                // Flash-decoding split-KV (issue #332): q8_0 cache, same gate as the fp32 path
                // (#312). q8_0 already guarantees kv_dim%32==0 so headDim%32==0 holds, but the
                // gate is kept uniform. Below it / split-disabled runs the byte-identical q8_0
                // single-workgroup spill path. The combine pass is dtype-agnostic.
                if (UseSplitKvDecodeQuantKv(position))
                {
                    AttentionSplitKvQuantKv(2, _q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                        _splitKvPartialO!, _splitKvPartialMeta!,
                        (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                        (uint)(position + 1), (uint)_maxSeqLen, window: window);
                }
                else
                {
                    _gpu.AttentionQ8_0(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                        _attnScoresScratch,
                        (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                        (uint)(position + 1), (uint)_maxSeqLen, window: window);
                }
            }
            else
            {
                _gpu.KvAppend(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                    (uint)(_numKvHeads * _headDim), (uint)position, (uint)_maxSeqLen);
                _gpu.RecordBarrier();

                // Flash-decoding split-KV (issue #312, OPT-IN): only past the 4096-slot
                // shared-memory fast path (where the single-workgroup scan collapses), with
                // headDim a multiple of 32 (matches the CUDA gate) and the partial buffers
                // allocated (gate + maxSplits≤256). Otherwise the byte-identical spill path runs.
                if (UseSplitKvDecodeFp32(position))
                {
                    AttentionSplitKvAuto(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                        _splitKvPartialO!, _splitKvPartialMeta!,
                        (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                        (uint)(position + 1), (uint)_maxSeqLen, window: window);
                }
                else
                {
                    _gpu.Attention(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                        _attnScoresScratch,
                        (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim,
                        (uint)(position + 1), (uint)_maxSeqLen, window: window);
                }
            }
            _gpu.RecordBarrier(); // attnOut done → output projection

            if (_wAttnGate is not null)
            {
                _gpu.SigmoidMulInPlace(_attnOut, _attnGateBuf!);
                _gpu.RecordBarrier();
            }
            _gpu.TimestampMark("attention");
            GpuMatMul(_hidden, _wo[layer], _attnOut);
            if (_hasAttnOutputBias)
            {
                _gpu.RecordBarrier();
                _gpu.AddInPlace(_hidden, _bo![layer]);
            }
            _gpu.RecordBarrier(); // hidden written → add

            // Sandwich norm (Gemma 2/3, not gemma4-exclusive): post-attention RmsNorm BEFORE the
            // residual add. Mirrors CPU ForwardPass.Decode.cs exactly.
            if (_wPostAttnNorm is not null)
            {
                _gpu.RmsNorm(_hidden, _hidden, _wPostAttnNorm[layer], _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }

            // Granite/MiniCPM: scale the sublayer output before it joins the residual stream.
            // Mirrors CPU ForwardPass.Decode.cs exactly.
            if (_hp.ResidualScale != 1f)
            {
                _gpu.ScaleInPlace(_hidden, _hp.ResidualScale);
                _gpu.RecordBarrier();
            }

            _gpu.TimestampMark("attn");
            if (_hp.UseParallelResidual)
            {
                // Parallel block (Cohere, GPT-NeoX): the FFN reads its own norm of the layer INPUT
                // (still in _residual), not attn-out + input; both sublayer outputs are added to
                // the input at the end. Mirrors ForwardPass.Decode's parallel branch.
                CopyBuffer(_parAttnOut!, _hidden);
                _gpu.RecordBarrier();
                NormRows(_normBuf, _residual, _wFfnNorm[layer], _bFfnNorm?[layer], 1);
                _gpu.RecordBarrier();
            }
            else
            {
                _gpu.AddInPlace(_hidden, _residual);
                _gpu.RecordBarrier(); // hidden done → FFN copy reads it

                CopyBuffer(_residual, _hidden);
                _gpu.RecordBarrier();

                NormRows(_normBuf, _hidden, _wFfnNorm[layer], _bFfnNorm?[layer], 1);
                _gpu.RecordBarrier();
            }

            if (IsMoeLayer(layer))
                GpuMoeFfn(layer);
            else
                GpuDenseFfn(layer);
            _gpu.TimestampMark("ffn");
            _gpu.RecordBarrier(); // hidden written → add

            // Sandwich norm: post-FFN RmsNorm BEFORE the residual add.
            if (_wPostFfwNorm is not null)
            {
                _gpu.RmsNorm(_hidden, _hidden, _wPostFfwNorm[layer], _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }

            // Granite/MiniCPM: scale the sublayer output before it joins the residual stream.
            if (_hp.ResidualScale != 1f)
            {
                _gpu.ScaleInPlace(_hidden, _hp.ResidualScale);
                _gpu.RecordBarrier();
            }

            if (_hp.UseParallelResidual)
            {
                _gpu.AddInPlace(_hidden, _parAttnOut!);
                _gpu.RecordBarrier();
            }
            _gpu.AddInPlace(_hidden, _residual);
            _gpu.RecordBarrier(); // hidden done → next layer's compute copy reads it
            _gpu.TimestampMark("layer_tail");

            CaptureHiddenTap(layer, position);
        }

        // Update TQ ring buffer state (after all layers used the same indices)
        if (_tqEnabled)
        {
            if (_fp32Count >= _tqFp32Window)
                _tqCompressedLen++;

            _fp32WriteIdx = (_fp32WriteIdx + 1) % _tqFp32Window;
            if (_fp32Count < _tqFp32Window)
                _fp32Count++;
        }
    }

    // ================================================================
    //  Gemma 4 (issue #309)
    // ================================================================

    /// <summary>
    /// Run one token through the Gemma 4 transformer on Vulkan. The faithful mirror of
    /// <see cref="CudaForwardPass"/>'s <c>ForwardGemma4</c> + <c>RunGemma4DeviceRegion</c>:
    /// per-layer head_dim (256 SWA / 512 global), per-head Q/K norm + plain V-norm, dual RoPE
    /// (global theta + rope_freqs vs SWA theta), attention_scale = 1.0 (via a √head_dim Q
    /// prescale so the shader's 1/√head_dim cancels), SWA windowing, k_eq_v global layers
    /// (V = raw K projection), sandwich norm (post-attn / post-ffw RMSNorm BEFORE the residual
    /// add), GELU-tanh FFN, per-layer output scale, and the final-logit softcap. PLE injection
    /// and shared-KV layer aliasing (issue #351) are wired for the E4B family. All dispatches are
    /// recorded into one command buffer and submitted once, like the dense Forward.
    /// </summary>
    /// <summary>Bisect probe for the Gemma4 Vulkan defect. Diagnostic only; unset in normal use.</summary>
    private static readonly string? s_gemma4Probe =
        Environment.GetEnvironmentVariable("STINGRAY_GEMMA4_PROBE");

    /// <summary>
    /// Layer split (<see cref="VulkanLayerSplitForwardPass"/>): the trunk stops after this many
    /// layers. Default: all of them.
    /// </summary>
    internal int LayerLimit { get; set; } = int.MaxValue;
    private readonly int _residentLayers;

    /// <summary>
    /// Embedding + PLE + layers [0, <see cref="LayerLimit"/>), then downloads the hidden state
    /// instead of computing logits. The CPU pass continues from there.
    /// </summary>
    /// <summary>
    /// Embedding + layers [0, <see cref="LayerLimit"/>), then the hidden state is downloaded instead
    /// of computing logits; a CPU <see cref="ForwardPass"/> continues from there.
    /// </summary>
    internal void ForwardHidden(int token, int position, Span<float> hiddenOut)
    {
        if (_isGemma4) { ForwardGemma4Hidden(token, position, hiddenOut); return; }
        _deepstackActive = false;
        UploadMRopePairPositions(position);
        if (_embOnCpu) EmbedToken(token);
        _gpu.BeginRecord();
        DispatchEmbedLookup(token);
        _gpu.RecordBarrier();
        if (_gpuPosEmbd is not null)
        {
            _gpu.EmbedLookup(_gpuPosEmbd, _posRow!, (uint)position, (uint)_embDim);
            _gpu.RecordBarrier();
            _gpu.AddInPlace(_hidden, _posRow!);
            _gpu.RecordBarrier();
        }
        if (_hp.EmbeddingScale != 1f)
        {
            _gpu.ScaleInPlace(_hidden, _hp.EmbeddingScale);
            _gpu.RecordBarrier();
        }
        RunStandardLayers(position);
        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_hidden, _embDim);
        _gpu.EndRecordAndSubmit();
        _gpu.ReadFromStaging(hiddenOut);
        _kvLength = Math.Max(_kvLength, position + 1);
    }

    private void ForwardGemma4Hidden(int token, int position, Span<float> hiddenOut)
    {
        if (_hasPle) BuildPerLayerRowUpload(token);
        _gpu.BeginRecord();
        if (_hasPle) _gpu.RecordTransferBarrier();
        EmbedTokenGemma4(token);
        _gpu.RecordBarrier();
        if (_hp.EmbeddingScale != 1f)
        {
            _gpu.ScaleInPlace(_hidden, _hp.EmbeddingScale);
            _gpu.RecordBarrier();
        }
        if (_hasPle) BuildPerLayerProjectionsGpu();
        RunGemma4Layers(position);
        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_hidden, _embDim);
        _gpu.EndRecordAndSubmit();
        _gpu.ReadFromStaging(hiddenOut);
        _kvLength = Math.Max(_kvLength, position + 1);
    }

    private ReadOnlySpan<float> ForwardGemma4(int token, int position)
    {
        // PLE row gather + upload (issue #351) must run BEFORE BeginRecord: UploadToExisting owns
        // its own command buffer (submit+wait), so it cannot be nested inside an active record.
        if (_hasPle) BuildPerLayerRowUpload(token);

        _gpu.BeginRecord();
        // Make the _gpuPleRow transfer write visible to the compute reads in BuildPerLayerProjectionsGpu.
        if (_hasPle) _gpu.RecordTransferBarrier();

        // 1. Embedding lookup → scale by sqrt(embDim).
        EmbedTokenGemma4(token);
        _gpu.RecordBarrier();
        if (_hp.EmbeddingScale != 1f)
        {
            _gpu.ScaleInPlace(_hidden, _hp.EmbeddingScale);
            _gpu.RecordBarrier();
        }

        // Bisect probe (STINGRAY_GEMMA4_PROBE=embed): submit here and report whether the state
        // is already non-finite BEFORE any layer runs. Splits the Gemma4 Vulkan defect search in
        // one shot — embedding/PLE-upload versus the 42-layer trunk. Diagnostic only; throws.
        if (s_gemma4Probe == "embed")
        {
            _gpu.RecordDownloadToStaging(_hidden, _embDim);
            _gpu.EndRecordAndSubmit();
            var probe = new float[_embDim];
            _gpu.ReadFromStaging(probe);
            int bad = 0; float amax = 0f;
            foreach (float v in probe)
            {
                if (!float.IsFinite(v)) bad++;
                else if (Math.Abs(v) > amax) amax = Math.Abs(v);
            }
            throw new InvalidOperationException(
                $"[gemma4-probe embed] token={token} embDim={_embDim} nonFinite={bad} maxAbsFinite={amax:E3} "
                + $"first8=[{string.Join(", ", probe.Take(8).Select(v => v.ToString("E3")))}]");
        }

        RecordStage(-1, StageCapture.Stages.Embed);

        // PLE per-layer projection cache (reads the scaled _hidden + _gpuPleRow). Built once per
        // token; ApplyPerLayerEmbedding consumes a slice of it inside each layer.
        if (_hasPle) BuildPerLayerProjectionsGpu();

        // 2. Transformer layers.
        RunGemma4Layers(position);

        // 3. Final norm + output projection + softcap.
        OutputNormInPlace(_hidden, 1);
        _gpu.RecordBarrier();
        GpuMatMul(_logits, _wOutput, _hidden);
        AddLogitBias(_logits, 1);
        if (_hp.LogitScale != 1f)
        {
            _gpu.RecordBarrier();
            _gpu.ScaleInPlace(_logits, _hp.LogitScale);
        }
        if (_hp.FinalLogitSoftcap > 0f)
        {
            _gpu.RecordBarrier();
            _gpu.SoftcapInPlace(_logits, _hp.FinalLogitSoftcap);
        }

        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_logits, _logitsBuf.Length);
        _gpu.EndRecordAndSubmit();
        _gpu.ReadFromStaging(_logitsBuf);
        GuardFiniteLogits();

        _kvLength = Math.Max(_kvLength, position + 1);
        return _logitsBuf;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Image input (issue #252) splices vision soft tokens into the decode stream across
    /// all supported architectures (Gemma 4, Gemma 3, LLaVA, etc.).
    /// </remarks>
    public bool SupportsEmbeddingInput => true;

    /// <summary>True when this model uses M-RoPE sections; register images with <see cref="AddMRopeImage"/>.</summary>
    public bool UsesMRope => _mropePairPos is not null;

    /// <summary>Registers an image whose <paramref name="nx"/> x <paramref name="ny"/> soft tokens occupy KV
    /// slots starting at <paramref name="startSlot"/>. Call before feeding them (see <see cref="ForwardPass.AddMRopeImage"/>).</summary>
    public void AddMRopeImage(int startSlot, int nx, int ny)
    {
        if (!UsesMRope || nx <= 0 || ny <= 0) return;
        _mropeImages.Add(startSlot, nx, ny);
    }

    /// <summary>Uploads this token's M-RoPE pair positions. Must run outside a recording.</summary>
    private void UploadMRopePairPositions(int position)
    {
        if (_mropePairPos is null) return;
        _mropeImages.FillPairPositions(_hp, position, _mropePairPosHost);
        UploadToExisting(_mropePairPos, _mropePairPosHost);
    }

    /// <summary>
    /// Forward one position from a PRECOMPUTED embedding (a vision soft token) instead of a
    /// token-table lookup. The Vulkan mirror of <see cref="ForwardPass.ForwardEmbedding"/>:
    /// the supplied embedding is uploaded into the device hidden buffer and the
    /// sqrt(EmbeddingDim) embedding scale is SKIPPED (the soft tokens arrive already final).
    /// For Gemma 4, PLE row upload and Gemma 4 layer execution run with padding token 0.
    /// For standard dense models, runs the standard layer sequence.
    /// </summary>
    public ReadOnlySpan<float> ForwardEmbedding(ReadOnlySpan<float> embedding, int position)
    {
        int nDs = _deepstack?.Length ?? 0;
        if (embedding.Length != _embDim && embedding.Length != _embDim * (1 + nDs))
            throw new ArgumentException(
                $"embedding length {embedding.Length} != model embedding dim {_embDim}" +
                (nDs > 0 ? $" (or {_embDim * (1 + nDs)} with {nDs} deepstack slices)." : "."));
        // Deepstack slices ride along for this token only; RunStandardLayers adds them before their mapped layers.
        _deepstackActive = embedding.Length > _embDim;
        if (_deepstackActive)
            for (int i = 0; i < nDs; i++)
                UploadToExisting(_deepstack![i], embedding.Slice((i + 1) * _embDim, _embDim));
        embedding = embedding[.._embDim];
        UploadMRopePairPositions(position);

        // 1. Upload the precomputed embedding into _hidden. No sqrt(d) scale.
        // Granite family: llama.cpp scales raw embeddings by f_embedding_scale too (ModelHyperparams.ScaleRawEmbeddings).
        if (_hp.ScaleRawEmbeddings && _hp.EmbeddingScale != 1f)
        {
            var scaled = embedding.ToArray();
            System.Numerics.Tensors.TensorPrimitives.Multiply(scaled, _hp.EmbeddingScale, scaled);
            embedding = scaled;
        }
        UploadToExisting(_hidden, embedding);

        if (_isGemma4)
        {
            if (_hasPle) BuildPerLayerRowUpload(0);

            // 2. Transformer layers + final norm/output/softcap
            _gpu.BeginRecord();
            _gpu.RecordTransferBarrier();
            if (_hasPle) BuildPerLayerProjectionsGpu();
            RunGemma4Layers(position);

            OutputNormInPlace(_hidden, 1);
            _gpu.RecordBarrier();
            GpuMatMul(_logits, _wOutput, _hidden);
        AddLogitBias(_logits, 1);
            if (_hp.LogitScale != 1f)
            {
                _gpu.RecordBarrier();
                _gpu.ScaleInPlace(_logits, _hp.LogitScale);
            }
            if (_hp.FinalLogitSoftcap > 0f)
            {
                _gpu.RecordBarrier();
                _gpu.SoftcapInPlace(_logits, _hp.FinalLogitSoftcap);
            }

            _gpu.RecordComputeToTransferBarrier();
            _gpu.RecordDownloadToStaging(_logits, _logitsBuf.Length);
            _gpu.EndRecordAndSubmit();
            _gpu.ReadFromStaging(_logitsBuf);
            GuardFiniteLogits();

            _kvLength = Math.Max(_kvLength, position + 1);
            return _logitsBuf;
        }
        else
        {
            _gpu.BeginRecord();
            _gpu.RecordTransferBarrier();
            RunStandardLayers(position);

            // Final norm + output projection
            _gpu.RecordBarrier();
            OutputNormInPlace(_hidden, 1);
            _gpu.RecordBarrier();
            GpuMatMul(_logits, _wOutput, _hidden);
        AddLogitBias(_logits, 1);
            if (_hp.LogitScale != 1f)
            {
                _gpu.RecordBarrier();
                _gpu.ScaleInPlace(_logits, _hp.LogitScale);
            }

            _gpu.RecordComputeToTransferBarrier();
            _gpu.RecordDownloadToStaging(_logits, _logitsBuf.Length);
            _gpu.EndRecordAndSubmit();
            _gpu.ReadFromStaging(_logitsBuf);
            GuardFiniteLogits();

            _kvLength = Math.Max(_kvLength, position + 1);
            return _logitsBuf;
        }
    }

    /// <summary>Gemma 4 embedding gather. Mirrors the CUDA path, but Vulkan ships only
    /// F32 + Q4_K + Q6_K embed-lookup shaders (the Q4_K_M tied embedding is Q4_K, the Q6_K
    /// variant stays raw via EmbedLookupQ6K; any other quant is dequantized to F32 at
    /// upload, taking the EmbedLookup path here).</summary>
    private void EmbedTokenGemma4(int token) => DispatchEmbedLookup(token);

    /// <summary>
    /// Dispatch the embedding lookup for <paramref name="token"/> into <see cref="_hidden"/>,
    /// choosing the shader by the embedding table's dtype. Q4_K and Q6_K tables are kept raw
    /// in VRAM (see embedding-upload branch); everything else was dequantized to F32 at upload.
    /// </summary>
    private void DispatchEmbedLookup(int token)
    {
        if (_embOnCpu) return;   // _hidden was filled by EmbedToken before recording began
        switch (_embDType)
        {
            case DType.Q4_K:
                _gpu.EmbedLookupQ4K(_gpuEmbedding, _hidden, (uint)token, (uint)_embDim);
                break;
            case DType.Q6_K:
                _gpu.EmbedLookupQ6K(_gpuEmbedding, _hidden, (uint)token, (uint)_embDim);
                break;
            default:
                _gpu.EmbedLookup(_gpuEmbedding, _hidden, (uint)token, (uint)_embDim);
                break;
        }
    }

    /// <summary>
    /// The per-layer Gemma 4 trunk, mirroring CUDA's <c>RunGemma4DeviceRegion</c> op-for-op.
    /// Records into the in-progress command buffer (caller owns BeginRecord/EndRecordAndSubmit).
    /// </summary>
    private void RunGemma4Layers(int position)
    {
        int L = Math.Min(_hp.NumLayers, LayerLimit);

        // Bisect probe (STINGRAY_GEMMA4_PROBE=layers): dump _hidden after EVERY layer in ONE
        // model load, then throw with the whole table. Splitting the command buffer per layer
        // costs one fence wait each — irrelevant for a diagnostic, and far cheaper than 42 runs
        // of a 4 GB model. Device buffers persist across submissions, so re-BeginRecord resumes
        // the trunk exactly where it left off. Reporting every layer (not stopping at the first
        // bad one) shows the magnitude drift leading up to the blow-up, which is what separates
        // "one layer is broken" from "the state diverges gradually".
        System.Text.StringBuilder? probeLog = null;
        float[]? probeScratch = null;
        if (s_gemma4Probe == "layers")
        {
            probeLog = new System.Text.StringBuilder(
                $"[gemma4-probe layers] hidden after each layer (embDim={_embDim}, position={position})\n"
                + "layer   hd   kv  shared  swa   kEqV  nonFinite      maxAbs         rms\n");
            probeScratch = new float[_embDim];
        }

        // Bisect probe (STINGRAY_GEMMA4_PROBE=stage0): the same trick one level finer — dump
        // every intermediate inside layer 0 and throw at the end of it. Used once `layers` shows
        // the state is already dead at layer 0, to name the single dispatch that kills it.
        bool stageProbe = s_gemma4Probe == "stage0";
        System.Text.StringBuilder? stageLog = stageProbe
            ? new System.Text.StringBuilder(
                $"[gemma4-probe stage0] layer 0 intermediates (embDim={_embDim}, position={position})\n"
                + $"{"stage",-26} {"n",6} {"nonFinite",9} {"maxAbs",11} {"rms",11}\n")
            : null;
        float[] stageScratch = stageProbe ? new float[_embDim] : [];
        // Keep the GELU inputs so a non-finite OUTPUT can be attributed to a specific input
        // value rather than to "the activation" in general.
        float[]? savedGate = null, savedUp = null;

        void Stage(string tag, Tensor t, int n)
        {
            if (stageLog is null) return;
            _gpu.RecordBarrier();
            _gpu.RecordComputeToTransferBarrier();
            _gpu.RecordDownloadToStaging(t, n);
            _gpu.EndRecordAndSubmit();
            if (stageScratch.Length < n) stageScratch = new float[n];
            _gpu.ReadFromStaging(stageScratch.AsSpan(0, n));

            int bad = 0, firstBad = -1; float amax = 0f; double sumsq = 0;
            for (int i = 0; i < n; i++)
            {
                float v = stageScratch[i];
                if (!float.IsFinite(v)) { bad++; if (firstBad < 0) firstBad = i; continue; }
                float a = Math.Abs(v);
                if (a > amax) amax = a;
                sumsq += (double)v * v;
            }
            stageLog.Append($"{tag,-26} {n,6} {bad,9} {amax,11:E3} {Math.Sqrt(sumsq / n),11:E3}");
            if (firstBad >= 0) stageLog.Append($"   firstBad=[{firstBad}]={stageScratch[firstBad]}");
            stageLog.Append('\n');

            if (tag.StartsWith("16", StringComparison.Ordinal)) savedGate = stageScratch[..n];
            if (tag.StartsWith("17", StringComparison.Ordinal)) savedUp = stageScratch[..n];
            // Attribute a GELU blow-up to its exact inputs: g, up, and the tanh argument the
            // shader actually forms. Without this the finding is "the activation NaNs", which
            // does not distinguish an overflowing tanh from a bad input.
            if (tag.StartsWith("18", StringComparison.Ordinal) && firstBad >= 0
                && savedGate is not null && savedUp is not null)
            {
                float g = savedGate[firstBad];
                double inner = 0.7978845608028654 * (g + 0.044715 * (double)g * g * g);
                stageLog.Append(
                    $"    gelu input at [{firstBad}]: g={g:R} up={savedUp[firstBad]:R} "
                    + $"tanhArg={inner:R} exp(2*tanhArg)={Math.Exp(2 * inner):R}\n");
            }
            _gpu.BeginRecord();
        }

        for (int layer = 0; layer < L; layer++)
        {
            int layerHd = _hp.LayerHeadDim![layer];
            int layerKv = _hp.LayerKvHeads is { } lkv ? lkv[layer] : _numKvHeads;
            int qDimL = _numHeads * layerHd;
            int kvDimL = layerKv * layerHd;
            // Shared-KV tail layers (issue #351) reuse the source layer's K/V cache pages and skip
            // their own K/V projection + norm + RoPE + append. They still compute Q and run
            // attention against the source layer's (effLayer) cache.
            int kvSrc = _hp.KvSourceLayer is { } ksl ? ksl[layer] : -1;
            bool kvShared = kvSrc >= 0;
            int effLayer = kvShared ? kvSrc : layer;
            bool isSwa = _hp.IsSwaLayer is { } swa && swa[layer];
            // Gemma 4 12B global layers carry no attn_v: V reuses the raw K projection
            // (attention_k_eq_v). Only meaningful on KV-owning layers.
            bool kEqV = !kvShared && _hp.AttentionKEqV && !isSwa && _wv[layer] is null;

            // Per-layer view tensors so each dispatch addresses exactly the active rows.
            var qView = new Tensor(TensorShape.D1(qDimL), DType.Float32, _q.Handle);
            var kView = new Tensor(TensorShape.D1(kvDimL), DType.Float32, _k.Handle);
            var vView = new Tensor(TensorShape.D1(kvDimL), DType.Float32, _v.Handle);
            var attnOutView = new Tensor(TensorShape.D1(qDimL), DType.Float32, _attnOut.Handle);

            Stage("00 hidden@entry", _hidden, _embDim);

            // a. attn_norm.
            CopyBuffer(_residual, _hidden);
            _gpu.RecordBarrier();
            _gpu.RmsNorm(_normBuf, _hidden, _wAttnNorm[layer], _hp.RmsNormEps);
            _gpu.RecordBarrier();
            Stage("01 attn_norm", _normBuf, _embDim);
            RecordStageOf(_normBuf, _embDim, layer, StageCapture.Stages.AttnNorm);

            // b. Q (always) + K/V projections (KV-owning layers only; read normBuf).
            GpuMatMul(qView, _wq[layer], _normBuf);
            if (!kvShared)
            {
                GpuMatMul(kView, _wk[layer], _normBuf);
                _gpu.RecordBarrier();
                if (kEqV)
                    _gpu.RecordComputeCopy(vView, kView); // V = raw K projection (pre-norm, pre-RoPE)
                else
                    GpuMatMul(vView, _wv[layer]!, _normBuf);
            }
            _gpu.RecordBarrier();
            Stage("02 q_proj", qView, qDimL);
            Stage("03 k_proj", kView, kvDimL);
            Stage("04 v_proj", vView, kvDimL);
            RecordStageOf(vView, kvDimL, layer, StageCapture.Stages.VProj);

            // c. Per-head Q/K norm (gemma4: shared [layerHd] weight per head, BEFORE RoPE).
            //    Q-norm always; K-norm only on KV-owning layers.
            if (_hasQkNorm && !_hp.UseL2QkNorm)
            {
                _gpu.HeadNorm(qView, _wQNormG4![layer], (uint)_numHeads, (uint)layerHd,
                    _hp.RmsNormEps, _hp.IsPerChannelQkNorm);
                if (!kvShared)
                    _gpu.HeadNorm(kView, _wKNormG4![layer], (uint)layerKv, (uint)layerHd,
                        _hp.RmsNormEps, _hp.IsPerChannelQkNorm);
                _gpu.RecordBarrier();
            }
            Stage("05 q_norm", qView, qDimL);
            Stage("06 k_norm", kView, kvDimL);

            // d. V-norm (REQUIRED): plain per-head RMSNorm (no learned weight) on every
            //    KV-owning layer (E4B and 12B alike). V is never RoPE'd.
            if (!kvShared)
            {
                _gpu.HeadNormPure(vView, (uint)layerKv, (uint)layerHd, _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }
            Stage("07 v_norm", vView, kvDimL);
            RecordStageOf(vView, kvDimL, layer, StageCapture.Stages.VNorm);

            // e. RoPE: global (non-SWA) layers use the rope_freqs table; SWA layers use plain
            //    NEOX RoPE at the SWA theta. Gemma uses NEOX/half rotation. Q always; K only on
            //    KV-owning layers (shared layers' K was RoPE'd by the source layer).
            float ropeTheta = isSwa ? _ropeThetaSwa : _hp.RopeTheta;
            if (!isSwa && _gpuRopeFreqs is { } rfTbl)
            {
                _gpu.RoPEWithFactors(qView, position, layerHd, ropeTheta, rfTbl);
                if (!kvShared)
                    _gpu.RoPEWithFactors(kView, position, layerHd, ropeTheta, rfTbl);
            }
            else
            {
                _gpu.RoPE(qView, position, layerHd, ropeTheta, _hp.IsNeoxRope);
                if (!kvShared)
                    _gpu.RoPE(kView, position, layerHd, ropeTheta, _hp.IsNeoxRope);
            }
            _gpu.RecordBarrier();
            Stage("08 q_rope", qView, qDimL);
            Stage("09 k_rope", kView, kvDimL);

            // f. KV append (KV-owning layers only; full context — no SWA ring modulo). Shared
            //    layers read the source layer's pages (effLayer) below without appending. Dtype-
            //    branched (issue #351 Phase 2): the bf16/q8_0 shaders take the SAME args as fp32
            //    and narrow the cache store internally; the fp32 K/V scratch views are the inputs
            //    regardless of cache dtype.
            if (!kvShared)
            {
                if (_kvDType == DType.BFloat16)
                    _gpu.KvAppendBf16(kView, vView, _gpuKCache[layer], _gpuVCache[layer],
                        (uint)kvDimL, (uint)position, (uint)_maxSeqLen);
                else if (_kvDType == DType.Q8_0)
                    _gpu.KvAppendQ8_0(kView, vView, _gpuKCache[layer], _gpuVCache[layer],
                        (uint)kvDimL, (uint)position, (uint)_maxSeqLen);
                else
                    _gpu.KvAppend(kView, vView, _gpuKCache[layer], _gpuVCache[layer],
                        (uint)kvDimL, (uint)position, (uint)_maxSeqLen);
                _gpu.RecordBarrier();
            }

            // g. attn_scale = 1.0: gemma4 does NOT use 1/sqrt(head_dim). The shader divides the
            //    score by sqrt(head_dim), so pre-scale Q by sqrt(head_dim) to cancel it to 1.0.
            _gpu.ScaleInPlace(qView, MathF.Sqrt(layerHd));
            _gpu.RecordBarrier();
            Stage("10 q_scaled", qView, qDimL);

            // h. Attention against the OWNING layer's cache (effLayer). SWA layers pass the
            //    sliding-window bound (the shared layer's OWN isSwa); global layers pass 0 (full
            //    causal). Dtype-branched (issue #351 Phase 2): bf16/q8_0 use the plain narrowed
            //    Attention variants (NO split-KV on gemma4), same args as the fp32 path; the
            //    shaders dequantize the per-layer cache internally. Q4_K-free; per-layer KV dtype.
            uint window = isSwa ? (uint)_hp.SlidingWindowSize : 0u;
            if (_kvDType == DType.BFloat16)
                _gpu.AttentionBf16(qView, _gpuKCache[effLayer], _gpuVCache[effLayer], attnOutView,
                    _attnScoresScratch,
                    (uint)_numHeads, (uint)layerKv, (uint)layerHd,
                    (uint)(position + 1), (uint)_maxSeqLen, window: window);
            else if (_kvDType == DType.Q8_0)
                _gpu.AttentionQ8_0(qView, _gpuKCache[effLayer], _gpuVCache[effLayer], attnOutView,
                    _attnScoresScratch,
                    (uint)_numHeads, (uint)layerKv, (uint)layerHd,
                    (uint)(position + 1), (uint)_maxSeqLen, window: window);
            else if (_splitKvEnabled && SplitKvGqaEnabled && _splitKvPartialO is not null && _splitKvPartialMeta is not null
                     && VulkanBackend.SupportsSplitKvGqa((uint)_numHeads, (uint)layerKv, (uint)layerHd))
                _gpu.AttentionSplitKvGqa(qView, _gpuKCache[effLayer], _gpuVCache[effLayer], attnOutView,
                    _splitKvPartialO, _splitKvPartialMeta,
                    (uint)_numHeads, (uint)layerKv, (uint)layerHd,
                    (uint)(position + 1), (uint)_maxSeqLen, window);
            else
                _gpu.Attention(qView, _gpuKCache[effLayer], _gpuVCache[effLayer], attnOutView,
                    _attnScoresScratch,
                    (uint)_numHeads, (uint)layerKv, (uint)layerHd,
                    (uint)(position + 1), (uint)_maxSeqLen, window: window);
            _gpu.RecordBarrier();
            Stage("11 attn_out", attnOutView, qDimL);
            RecordStageOf(attnOutView, qDimL, layer, StageCapture.Stages.AttnOut);

            // i. Output projection: _wo[layer] is [embDim, qDimL]; attnOutView has qDimL rows.
            GpuMatMul(_hidden, _wo[layer], attnOutView);
            _gpu.RecordBarrier();
            Stage("12 o_proj", _hidden, _embDim);
            RecordStage(layer, StageCapture.Stages.OProj);

            // j. Sandwich norm: post-attn RMSNorm on the O output BEFORE the residual add.
            if (_wPostAttnNorm is not null)
            {
                _gpu.RmsNorm(_hidden, _hidden, _wPostAttnNorm[layer], _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }
            Stage("13 post_attn_norm", _hidden, _embDim);
            _gpu.AddInPlace(_hidden, _residual);
            _gpu.RecordBarrier();
            Stage("14 attn_residual", _hidden, _embDim);
            RecordStage(layer, StageCapture.Stages.PostAttnResidual);

            // k. FFN: ffn_norm → gate/up → GELU-tanh → down.
            CopyBuffer(_residual, _hidden);
            _gpu.RecordBarrier();
            _gpu.RmsNorm(_normBuf, _hidden, _wFfnNorm[layer], _hp.RmsNormEps);
            _gpu.RecordBarrier();
            Stage("15 ffn_norm", _normBuf, _embDim);
            GpuMatMul(_ffnGate, _wGate[layer], _normBuf);
            GpuMatMul(_ffnUp, _wUp[layer], _normBuf);
            _gpu.RecordBarrier();
            Stage("16 ffn_gate", _ffnGate, _intermDim);
            Stage("17 ffn_up", _ffnUp, _intermDim);
            _gpu.GeluTanhMul(_ffnGate, _ffnUp);
            _gpu.RecordBarrier();
            Stage("18 gelu_mul", _ffnGate, _intermDim);
            GpuMatMul(_hidden, _wDown[layer], _ffnGate);
            _gpu.RecordBarrier();
            Stage("19 ffn_down", _hidden, _embDim);

            // l. Sandwich norm: post-ffw RMSNorm on the down output BEFORE the residual add.
            if (_wPostFfwNorm is not null)
            {
                _gpu.RmsNorm(_hidden, _hidden, _wPostFfwNorm[layer], _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }
            Stage("20 post_ffw_norm", _hidden, _embDim);
            _gpu.AddInPlace(_hidden, _residual);
            _gpu.RecordBarrier();
            Stage("21 ffn_residual", _hidden, _embDim);
            RecordStage(layer, StageCapture.Stages.PostFfnResidual);

            // PLE injection (issue #351): after the post-FFN residual add, before the per-layer
            // output gain. Mirrors the CPU/CUDA ordering — applying the scale before PLE breaks
            // the residual balance.
            if (_hasPle)
                ApplyPerLayerEmbedding(layer);
            Stage("22 ple", _hidden, _embDim);
            RecordStage(layer, StageCapture.Stages.PostPle);

            // m. Per-layer scalar output gain.
            if (_layerOutputScale is not null)
            {
                _gpu.ScaleInPlace(_hidden, _layerOutputScale[layer]);
                _gpu.RecordBarrier();
            }
            Stage("23 layer_scale", _hidden, _embDim);
            RecordStage(layer, StageCapture.Stages.LayerOutput);

            CaptureHiddenTap(layer, position);

            if (stageLog is not null)
                throw new InvalidOperationException(stageLog.ToString());

            if (probeLog is not null)
            {
                // Own barriers: the layer body's trailing barrier is conditional, so do not
                // rely on it. RecordBarrier also republishes the layer's writes for the NEXT
                // submission's shader reads — a fence wait alone is an execution dependency,
                // not a memory one.
                _gpu.RecordBarrier();
                _gpu.RecordComputeToTransferBarrier();
                _gpu.RecordDownloadToStaging(_hidden, _embDim);
                _gpu.EndRecordAndSubmit();
                _gpu.ReadFromStaging(probeScratch!);

                int bad = 0; float amax = 0f; double sumsq = 0;
                foreach (float v in probeScratch!)
                {
                    if (!float.IsFinite(v)) { bad++; continue; }
                    float a = Math.Abs(v);
                    if (a > amax) amax = a;
                    sumsq += (double)v * v;
                }
                probeLog.Append(
                    $"{layer,5}  {layerHd,3}  {layerKv,3}  {(kvShared ? "yes" : "no"),6}  "
                    + $"{(isSwa ? "yes" : "no"),3}  {(kEqV ? "yes" : "no"),5}  {bad,9}  "
                    + $"{amax,10:E3}  {Math.Sqrt(sumsq / _embDim),10:E3}\n");

                _gpu.BeginRecord();
            }
        }

        if (probeLog is not null)
            throw new InvalidOperationException(probeLog.ToString());
    }

    // ================================================================
    //  Gemma 4 Per-Layer-Embedding (PLE), issue #351
    // ================================================================

    /// <summary>
    /// CPU gather + dequant of the active token's PLE row, then upload it to <see cref="_gpuPleRow"/>.
    /// MUST run OUTSIDE the command-buffer record (UploadToExisting submits + waits its own buffer).
    /// Mirrors the CPU-dequant prologue of <c>CudaForwardPass.BuildPerLayerProjectionsGpu</c>.
    /// <para>The per_layer_token_embd table is ~3–4 GB (token-major: one stackedDim-wide row per
    /// token), so the row offset <c>token * bytesPerRow</c> exceeds int.MaxValue and a
    /// <c>Span.Slice(int,int)</c> can't address it. We take a raw <c>byte*</c> base pointer from the
    /// mmap (<see cref="GgufModel.GetTensorDataPtr"/>) and index it by a <c>long</c> — the same
    /// approach as the CPU/CUDA references.</para>
    /// </summary>
    private void BuildPerLayerRowUpload(int token)
    {
        int stackedDim = _hp.NumLayers * _pleWidth;
        int bytesPerRow = (stackedDim / DTypeInfo.BlockSize(_pleTokenEmbedInfo.DType))
                        * DTypeInfo.BytesPerBlock(_pleTokenEmbedInfo.DType);
        byte* rowPtr = _model.GetTensorDataPtr(_pleTokenEmbedInfo) + (long)token * bytesPerRow;
        var rowHost = _pleRowHost!.AsSpan(0, stackedDim);
        if (_pleTokenEmbedInfo.DType == DType.Float32)
            new ReadOnlySpan<float>((float*)rowPtr, stackedDim).CopyTo(rowHost);
        else
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(rowPtr, bytesPerRow),
                rowHost, _pleTokenEmbedInfo.DType, stackedDim);
        UploadToExisting(_gpuPleRow!, rowHost);
    }

    /// <summary>
    /// In-record GPU build of the per-layer projection cache (once per token). Mirrors CPU
    /// <c>ForwardPass.BuildPerLayerProjections</c> and <c>CudaForwardPass.BuildPerLayerProjectionsGpu</c>:
    /// scale the PLE row by sqrt(PleWidth), project through per_layer_model_proj, scale by
    /// 1/sqrt(EmbeddingDim), per-layer RmsNorm (per_layer_proj_norm) + add the same-slice PLE row,
    /// scale by 1/sqrt(2). Records into the in-progress command buffer.
    /// </summary>
    private void BuildPerLayerProjectionsGpu()
    {
        int L = _hp.NumLayers;
        // Per-embedding-table scaling: sqrt(PleWidth) = 16 for Gemma 4.
        _gpu.ScaleInPlace(_gpuPleRow!, MathF.Sqrt(_pleWidth));
        _gpu.RecordBarrier();
        // proj_per_layer = per_layer_model_proj @ hidden → [stackedDim].
        GpuMatMul(_gpuProjPerLayer!, _gpuPerLayerModelProj!, _hidden);
        _gpu.RecordBarrier();
        _gpu.ScaleInPlace(_gpuProjPerLayer!, 1.0f / MathF.Sqrt(_embDim));
        _gpu.RecordBarrier();
        // Per-layer RmsNorm (one block per pleWidth row), then whole-buffer add + scale.
        _gpu.RmsNormBatched(_gpuProjPerLayer!, _gpuProjPerLayer!, _gpuPerLayerProjNorm!,
            _pleWidth, L, _hp.RmsNormEps);
        _gpu.RecordBarrier();
        _gpu.AddInPlace(_gpuProjPerLayer!, _gpuPleRow!);
        _gpu.RecordBarrier();
        _gpu.ScaleInPlace(_gpuProjPerLayer!, 1.0f / MathF.Sqrt(2f));
        _gpu.RecordBarrier();
    }

    /// <summary>
    /// Inject the layer's PLE residual: <c>gelu_tanh(inp_gate @ hidden) * proj_per_layer[L]
    /// → proj @ → post_norm → add to hidden</c>. Runs after the post-FFN residual add, before
    /// layer_output_scale. Mirrors CPU <c>ForwardPass.ApplyPerLayerEmbedding</c> /
    /// <c>CudaForwardPass.ApplyPerLayerEmbeddingGpu</c>. Vulkan has no offset views, so the proj
    /// slice is extracted into <see cref="_gpuPleSlice"/> via a region copy before GeluTanhMul
    /// (which writes gate = gelu_tanh(gate)*slice in place — gate is _gpuPleX, the FIRST arg).
    /// Records into the in-progress command buffer.
    /// </summary>
    private void ApplyPerLayerEmbedding(int layer)
    {
        // gate = inp_gate @ hidden → [pleWidth].
        GpuMatMul(_gpuPleX!, _gpuInpGate![layer], _hidden);
        _gpu.RecordBarrier();
        // Extract proj_per_layer[layer] (no offset views on Vulkan): copy the pleWidth-wide slice.
        CopyBufferRegion(_gpuPleSlice!, 0, _gpuProjPerLayer!,
            (long)layer * _pleWidth * sizeof(float), (long)_pleWidth * sizeof(float));
        _gpu.RecordBarrier();
        _gpu.GeluTanhMul(_gpuPleX!, _gpuPleSlice!);
        _gpu.RecordBarrier();
        // proj output → [embDim].
        GpuMatMul(_gpuPleY!, _gpuPleProj![layer], _gpuPleX!);
        _gpu.RecordBarrier();
        _gpu.RmsNorm(_gpuPleY!, _gpuPleY!, _gpuPlePostNorm![layer], _hp.RmsNormEps);
        _gpu.RecordBarrier();
        _gpu.AddInPlace(_hidden, _gpuPleY!);
        _gpu.RecordBarrier();
    }

    /// <summary>Load a single F32 scalar tensor (any source dtype) into a managed float. Used for
    /// Gemma 4's per-layer <c>layer_output_scale.weight</c>. Mirrors the CUDA helper.</summary>
    private float LoadScalarF32(string name)
    {
        var info = _model.FindTensor(name)
            ?? throw new InvalidOperationException($"Missing tensor: {name}");
        var data = _model.GetTensorData(info);
        Span<float> buf = stackalloc float[1];
        if (info.DType == DType.Float32)
            MemoryMarshal.Cast<byte, float>(data).Slice(0, 1).CopyTo(buf);
        else
            Dequantize.ToFloat32(data, buf, info.DType, 1);
        return buf[0];
    }

    // ================================================================
    //  Helpers
    // ================================================================

    private void GpuMatMul(Tensor output, Tensor weights, Tensor input)
    {
        _gpu.MatMul(output, weights, input, WeightDType(weights));
    }

    /// <summary>Recorded weight dtype (defaults to Q4_K to match <see cref="GpuMatMul"/>).</summary>
    private DType WeightDType(Tensor weights) =>
        _weightDTypes.GetValueOrDefault(weights.Handle, DType.Q4_K);

    /// <summary>
    /// Batched trunk for k-token speculative verify (issue #308 PR1c). Processes all k draft tokens
    /// through ONE command buffer, reading each weight matrix from VRAM exactly once via
    /// <c>MatMulBatched</c> (the weight-amortization). The per-token reductions (RmsNorm, QK-norm,
    /// RoPE) and the position-dependent KV-append + causal attention run as a K-loop with
    /// gather/scatter to single-token temp buffers (the existing single-query scratch), while the
    /// position-independent elementwise ops (residual copy/add, SiLuMul) run once over the whole
    /// [K][dim] buffer. Bit-exact to <see cref="BatchVerifyKLoop"/> by construction.
    /// <para>Op ordering MIRRORS the single-query <see cref="Forward"/> exactly (the #157 QK-norm /
    /// RoPE ordering branches included). RoPE position for token i is startPos+i; the attention
    /// seqLen for token i is startPos+i+1 (causal among the k tokens). Only the non-TQ fp32 KV path
    /// is reachable here — <see cref="SupportsBatchVerify"/> excludes TurboQuant, and
    /// <see cref="_canBatchedTrunk"/> excludes Gemma-4/MoE; bf16/q8_0 KV stores still work (the
    /// per-token append/attention dispatch the matching narrowed shaders).</para>
    /// </summary>
    private float[][] BatchVerifyBatched(int[] tokens, int startPos)
    {
        int k = tokens.Length;
        EnsureBatchVerifyScratch(k, withLogits: true);   // verify reads all k rows' logits

        // Cache must hold exactly startPos positions; soft-truncate (the per-token KvAppend below
        // overwrites any stale rewound slots at [startPos, startPos+k)).
        TruncateTo(startPos);

        int embDim = _embDim;

        // Spec-decode verify accepts on argmax, so the int8 activation path's small perturbation
        // costs at most a rejected draft token, never correctness — take the faster path.
        RecordBatchedTrunk(tokens, startPos, k, allowInt8: true, allowFlashAttention: false);

        // Final norm: all k rows of [K][embDim] in one batched dispatch (in-place is safe — each
        // row's sum-of-squares is reduced into shared memory before any element is written back).
        // Then batched output projection → logitsK. Verify needs EVERY row's logits (that is the
        // point — it compares each draft token against the target), unlike prefill, which needs
        // only the last and therefore skips this whole vocab-sized projection for k-1 rows.
        OutputNormInPlace(_hiddenK, k);
        _gpu.RecordBarrier();
        _gpu.MatMulBatched(_logitsK, _wOutput, _hiddenK, k, WeightDType(_wOutput));
        AddLogitBias(_logitsK, k);
        if (_hp.LogitScale != 1f)
        {
            _gpu.RecordBarrier();
            _gpu.ScaleInPlace(_logitsK, _hp.LogitScale);
        }

        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_logitsK, _logitsKBuf!.Length);
        _gpu.EndRecordAndSubmit();
        _gpu.ReadFromStaging(_logitsKBuf);

        // The per-token KvAppend wrote slots [startPos, startPos+k); advance the length counter.
        _kvLength = Math.Max(_kvLength, startPos + k);

        // Split into k logit rows.
        int vocab = _hp.VocabSize;
        var result = new float[k][];
        for (int i = 0; i < k; i++)
        {
            var row = new float[vocab];
            Array.Copy(_logitsKBuf, (long)i * vocab, row, 0, vocab);
            result[i] = row;
        }
        return result;
    }

    /// <summary>
    /// Records the shared weight-amortizing trunk for <paramref name="k"/> tokens at contiguous
    /// positions [<paramref name="startPos"/>, <paramref name="startPos"/> + k): embed, then every
    /// layer's norm / QKV / QK-norm / RoPE / KvAppend+attention / O-projection / FFN, leaving the
    /// post-last-layer hidden states in <see cref="_hiddenK"/> with the command buffer STILL
    /// RECORDING. The caller opens nothing and must close it (final norm, whatever output
    /// projection it needs, then <c>EndRecordAndSubmit</c>).
    ///
    /// <para>Two callers with different tails: <see cref="BatchVerifyBatched"/> (speculative decode
    /// — needs all k rows' logits) and <see cref="PrefillBatchedChunk"/> (prefill — needs only the
    /// last row's, or none at all for a non-final chunk). The attention is causal with token i
    /// attending [0, startPos+i], which is simultaneously verify's semantics and prefill's, which
    /// is why one trunk serves both.</para>
    ///
    /// <para>Caller must have run <see cref="EnsureBatchVerifyScratch"/>(k) first, and must satisfy
    /// <see cref="_canBatchedTrunk"/>.</para>
    /// </summary>
    private void RecordBatchedTrunk(ReadOnlySpan<int> tokens, int startPos, int k, bool allowInt8,
        bool allowFlashAttention, int promptBase = 0, int snapWStart = -1, int snapW = 0)
    {
        int qDim = _numHeads * _headDim;
        int kvDim = _numKvHeads * _headDim;
        int embDim = _embDim;
        const int f32 = sizeof(float);

        // Per-token single-token temps (reuse the single-query scratch buffers as gather targets).
        // _hidden/_normBuf are [embDim], _q is [numHeads*headDim], _k/_v [numKvHeads*headDim],
        // _attnOut [numHeads*headDim], _ffnGate/_ffnUp [ffnScratchDim].

        _gpu.BeginRecord();

        // ── Embed: K-loop lookup into the [K][embDim] hidden buffer. ──
        // DispatchEmbedLookup writes _hidden (offset 0); copy each token's row into _hiddenK[i].
        for (int i = 0; i < k; i++)
        {
            DispatchEmbedLookup(tokens[i]);
            _gpu.RecordBarrier();
            // Same missing-EmbeddingScale gap as the single-token standard Forward path (fixed
            // alongside it, 2026-09-02) — this batched trunk serves both prefill and speculative
            // batch-verify, so every token here needs the same sqrt(embDim) scale Gemma 3/1/2
            // require.
            if (_hp.EmbeddingScale != 1f)
            {
                _gpu.ScaleInPlace(_hidden, _hp.EmbeddingScale);
                _gpu.RecordBarrier();
            }
            if (_gpuPosEmbd is not null)
            {
                // GPT-2 learned position row for this token's absolute position.
                _gpu.EmbedLookup(_gpuPosEmbd, _posRow!, (uint)(startPos + i), (uint)embDim);
                _gpu.RecordBarrier();
                _gpu.AddInPlace(_hidden, _posRow!);
                _gpu.RecordBarrier();
            }
            _gpu.RecordComputeCopyRegion(_hiddenK, (long)i * embDim * f32, _hidden, 0, (long)embDim * f32);
            _gpu.RecordBarrier();
        }

        for (int layer = 0; layer < _hp.NumLayers; layer++)
        {
            // Sliding-window attention (Gemma 3, Cohere2, ...) + per-layer RoPE theta: same real
            // gap as RunStandardLayers had (fixed 2026-09-02) — this batched trunk serves prefill,
            // which is where SWA/local-theta actually matters most (every prompt goes through it).
            // NOTE: AttentionBatched/AttentionBatchedFlash/AttentionBatchedBf16/AttentionBatchedQ8_0
            // have NO window parameter at all (no shader support) — SWA layers are forced onto the
            // per-token BatchVerifyAppendAttend fallback below (which DOES support window, fixed
            // alongside this), trading batched-attention throughput for correctness on those layers
            // rather than silently running full causal attention on an SWA layer.
            bool isSwa = _hp.IsSwaLayer is { } swaArr && swaArr[layer];
            float layerRopeTheta = isSwa && _ropeThetaSwa > 0f ? _ropeThetaSwa : _hp.RopeTheta;

            // residualK = hiddenK (whole buffer, elementwise).
            _gpu.RecordComputeCopy(_residualK, _hiddenK);
            _gpu.RecordBarrier();

            // attn RmsNorm: all k rows of [K][embDim] in one batched dispatch (was a per-token
            // gather/op/scatter K-loop). Bit-identical: each row normalized independently with the
            // shared attn-norm weight.
            NormRows(_normK, _hiddenK, _wAttnNorm[layer], _bAttnNorm?[layer], k);
            _gpu.RecordBarrier();

            // Q/K/V projections: batched (weight read once for all k tokens).
            _gpu.MatMulBatched(_qK, _wq[layer], _normK, k, WeightDType(_wq[layer]), allowInt8);
            _gpu.MatMulBatched(_kK, _wk[layer], _normK, k, WeightDType(_wk[layer]), allowInt8);
            _gpu.MatMulBatched(_vK, _wv[layer], _normK, k, WeightDType(_wv[layer]), allowInt8);
            _gpu.RecordBarrier();

            if (_hasAttnBias)
            {
                // Per-channel bias, identical for every token: one broadcast add over all k rows.
                _gpu.AddRowBroadcastInPlace(_qK, _bq![layer], k, qDim);
                _gpu.AddRowBroadcastInPlace(_kK, _bk![layer], k, kvDim);
                _gpu.AddRowBroadcastInPlace(_vK, _bv![layer], k, kvDim);
                _gpu.RecordBarrier();
            }

            bool useRoPE = _hp.NoRopeLayerStep == 0
                || (layer + 1) % _hp.NoRopeLayerStep != 0;
            if (_hp.RopeOnlySwaLayers) useRoPE = useRoPE && isSwa;

            // QK-norm + RoPE (issue #157 ordering, mirrors Forward), now BATCHED over all k rows
            // of _qK/_kK in a handful of dispatches instead of the per-token gather/op/scatter
            // K-loop. The L2-norm QK-norm path (UseL2QkNorm) is Llama4-only and excluded by
            // _canBatchedTrunk (MoE), so it is unreachable here — asserted, not batched.
            System.Diagnostics.Debug.Assert(!_hp.UseL2QkNorm, "Batched trunk excludes L2 QK-norm (Llama4/MoE).");

            if (_hasQkNorm && !_hp.QkNormAfterRope)
            {
                // Per-head RMS QK-norm: each of the k rows normalized independently with the
                // shared per-head weight — bit-identical to k HeadNorm calls.
                QkNormBatched(_qK, _wqNorm![layer], _numHeads, k);
                QkNormBatched(_kK, _wkNorm![layer], _numKvHeads, k);
                _gpu.RecordBarrier();
            }

            if (useRoPE)
            {
                // RoPE: row r uses position startPos+r (per-token absolute position via base_pos
                // + gl_WorkGroupID.y in the shader) — bit-identical to k RoPE calls.
                if (_partialRope)
                {
                    _gpu.RoPEPartialBatched(_qK, startPos, _headDim, _hp.RopeDim, layerRopeTheta, _numHeads, k, neox: true);
                    _gpu.RoPEPartialBatched(_kK, startPos, _headDim, _hp.RopeDim, layerRopeTheta, _numKvHeads, k, neox: true);
                }
                else if (_ropeFactors is not null)
                {
                    _gpu.RoPEFactorsBatched(_qK, startPos, _headDim, _numHeads, k, layerRopeTheta, _hp.IsNeoxRope, _ropeFactors, _ropeMscale);
                    _gpu.RoPEFactorsBatched(_kK, startPos, _headDim, _numKvHeads, k, layerRopeTheta, _hp.IsNeoxRope, _ropeFactors, _ropeMscale);
                }
                else
                {
                    _gpu.RoPEBatched(_qK, startPos, _headDim, _numHeads, k, layerRopeTheta, _hp.IsNeoxRope);
                    _gpu.RoPEBatched(_kK, startPos, _headDim, _numKvHeads, k, layerRopeTheta, _hp.IsNeoxRope);
                }
                _gpu.RecordBarrier();
            }

            if (_hasQkNorm && _hp.QkNormAfterRope)
            {
                QkNormBatched(_qK, _wqNorm![layer], _numHeads, k);
                QkNormBatched(_kK, _wkNorm![layer], _numKvHeads, k);
                _gpu.RecordBarrier();
            }

            // SnapKV (issue #59): capture the post-RoPE / post-QK-norm queries for the trailing
            // scoring window, exactly what the per-token Forward path writes via
            // _snapKvCaptureSlot. _qK already holds all k queries in their final form, so this is
            // a strided copy, not recomputation — which is what lets SnapKV coexist with the
            // batched trunk instead of forcing the whole prefill onto the per-token loop
            // (previously an 8x cliff for any prompt above the SnapKV budget).
            if (snapW > 0 && _snapKvQCapture is { } capBuf)
            {
                for (int i = 0; i < k; i++)
                {
                    int slot = promptBase + i - snapWStart;
                    if (slot < 0 || slot >= snapW) continue;
                    long dstElems = ((long)layer * _snapKvQCaptureW + slot) * qDim;
                    _gpu.RecordComputeCopyRegion(capBuf, dstElems * sizeof(float),
                        _qK, (long)i * qDim * sizeof(float), (long)qDim * sizeof(float));
                }
                _gpu.RecordBarrier();
            }

            // AttentionScaleOverride (Granite, etc.): same Q-prescale trick as the single-token
            // RunStandardLayers path above and as Gemma 4's attn_scale=1.0 case (RunGemma4Layers),
            // generalized. The batched attention shaders below hardcode score /= sqrt(head_dim);
            // pre-scale every row of _qK by (AttentionScaleOverride * sqrt(head_dim)) so that
            // cancels down to exactly AttentionScaleOverride. Applies uniformly to all k rows —
            // the batched buffer is one flat [k * qDim] array, so a whole-buffer scalar multiply
            // is correct.
            if (_hp.AttentionScaleOverride != 0f)
            {
                _gpu.ScaleInPlace(_qK, _hp.AttentionScaleOverride * MathF.Sqrt(_headDim));
                _gpu.RecordBarrier();
            }

            // KvAppend + Attention over the k tokens so token i attends to [0, startPos+i] (causal
            // among the k tokens; seqLen = startPos+i+1) — bit-identical to k sequential Forwards.
            // When the whole causal range fits the 4096 shared-score fast path (startPos+k ≤ 4096):
            // one BATCHED KvAppend (all k K/V appended at once) + one BATCHED attention dispatch
            // (k queries, each query i causal over [0, startPos+i]) reading _qK / writing _attnOutK
            // directly — no per-token gather/scatter. The batched attention shader is an independent
            // per-(head, query) copy of the single-query fast path with seqLen=startPos+i+1, so it is
            // bit-identical to the per-token K-loop below FOR THE SAME KV dtype. The KV-dtype variants
            // (fp32 / bf16 / q8_0) reuse the same narrowed read/write idioms as the single-token
            // append/attention. Otherwise (startPos+k beyond the 4096 fast path, or a KV dtype without
            // a batched shader) fall back to the interleaved per-token K-loop (BatchVerifyAppendAttend).
            //
            // fp32 additionally prefers the FLASH kernel (one workgroup per head, online softmax,
            // K/V streamed once and reused across all k queries). It is the same computation but
            // NOT bit-identical — the running max/sum rescales as it goes — so it is used for
            // prefill, where the contract is FP-tolerance parity with the per-token path, and NOT
            // for spec-decode verify, which the argmax accept rule makes tolerant anyway but whose
            // established contract is exactness. It also has no 4096 ceiling, since it never
            // materialises a score array, which is why it is allowed to widen `batchedAttn`.
            // bf16 KV gets the flash kernel too (perf-loop iteration 44). It was previously gated to
            // fp32 only, which silently cost narrowed-KV prefill the whole iteration-31 win: bf16
            // fell back to AttentionBatchedBf16, whose per-(head, query) dispatch re-reads the
            // entire K/V cache per query. Measured 49.3 → 20.3 t/s prefill at 2898 tokens purely
            // from that fallback. q8_0 still has no flash variant (block-dequant in the tile load),
            // so it keeps the old path.
            bool flashAttn = !isSwa && allowFlashAttention
                && _kvDType is DType.Float32 or DType.BFloat16
                && _headDim <= VulkanBackend.FlashAttentionMaxHeadDim && k >= 1;   // above FlashAttentionMaxQueries it runs as slices (RecordBatchedFlashAttention)
            bool batchedAttn = !isSwa && (flashAttn
                || (startPos + k <= 4096 && _kvDType is DType.Float32 or DType.BFloat16 or DType.Q8_0));
            if (batchedAttn)
            {
                switch (_kvDType)
                {
                    case DType.Float32:
                        _gpu.KvAppendBatched(_kK, _vK, _gpuKCache[layer], _gpuVCache[layer],
                            (uint)kvDim, (uint)startPos, k, (uint)_maxSeqLen);
                        _gpu.RecordBarrier();
                        if (flashAttn)
                            RecordBatchedFlashAttention(layer, startPos, k, kvBf16: false);
                        else
                            _gpu.AttentionBatched(_qK, _gpuKCache[layer], _gpuVCache[layer], _attnOutK,
                                (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, (uint)startPos, k, (uint)_maxSeqLen);
                        break;
                    case DType.BFloat16:
                        _gpu.KvAppendBatchedBf16(_kK, _vK, _gpuKCache[layer], _gpuVCache[layer],
                            (uint)kvDim, (uint)startPos, k, (uint)_maxSeqLen);
                        _gpu.RecordBarrier();
                        if (flashAttn)
                            RecordBatchedFlashAttention(layer, startPos, k, kvBf16: true);
                        else
                            _gpu.AttentionBatchedBf16(_qK, _gpuKCache[layer], _gpuVCache[layer], _attnOutK,
                                (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, (uint)startPos, k, (uint)_maxSeqLen);
                        break;
                    case DType.Q8_0:
                        _gpu.KvAppendBatchedQ8_0(_kK, _vK, _gpuKCache[layer], _gpuVCache[layer],
                            (uint)kvDim, (uint)startPos, k, (uint)_maxSeqLen);
                        _gpu.RecordBarrier();
                        _gpu.AttentionBatchedQ8_0(_qK, _gpuKCache[layer], _gpuVCache[layer], _attnOutK,
                            (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, (uint)startPos, k, (uint)_maxSeqLen);
                        break;
                }
                _gpu.RecordBarrier();
            }
            else
            {
                for (int i = 0; i < k; i++)
                {
                    int position = startPos + i;
                    _gpu.RecordComputeCopyRegion(_q, 0, _qK, (long)i * qDim * f32, (long)qDim * f32);
                    _gpu.RecordComputeCopyRegion(_k, 0, _kK, (long)i * kvDim * f32, (long)kvDim * f32);
                    _gpu.RecordComputeCopyRegion(_v, 0, _vK, (long)i * kvDim * f32, (long)kvDim * f32);
                    _gpu.RecordBarrier();

                    BatchVerifyAppendAttend(layer, position, isSwa ? (uint)_hp.SlidingWindowSize : 0u);

                    _gpu.RecordComputeCopyRegion(_attnOutK, (long)i * qDim * f32, _attnOut, 0, (long)qDim * f32);
                    _gpu.RecordBarrier();
                }
            }

            // O projection: batched (weight read once). hiddenK = Wo · attnOutK.
            _gpu.MatMulBatched(_hiddenK, _wo[layer], _attnOutK, k, WeightDType(_wo[layer]), allowInt8);
            _gpu.RecordBarrier();

            if (_hasAttnOutputBias)
            {
                _gpu.AddRowBroadcastInPlace(_hiddenK, _bo![layer], k, embDim);
                _gpu.RecordBarrier();
            }

            // Sandwich norm (Gemma 2/3, not gemma4-exclusive): post-attention RmsNorm over all k
            // rows BEFORE the residual add — same real gap as RunStandardLayers had, fixed
            // alongside it. Mirrors CPU ForwardPass.Decode.cs exactly.
            if (_wPostAttnNorm is not null)
            {
                _gpu.RmsNormBatched(_hiddenK, _hiddenK, _wPostAttnNorm[layer], embDim, k, _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }

            // Granite/MiniCPM: scale the sublayer output before it joins the residual stream.
            // Mirrors CPU ForwardPass.PrefillCore.cs / RunStandardLayers exactly.
            if (_hp.ResidualScale != 1f)
            {
                _gpu.ScaleInPlace(_hiddenK, _hp.ResidualScale);
                _gpu.RecordBarrier();
            }

            if (_hp.UseParallelResidual)
            {
                // Parallel block: see RunStandardLayers. _residualK still holds the layer input.
                _gpu.RecordComputeCopy(_parAttnOutK!, _hiddenK);
                _gpu.RecordBarrier();
                NormRows(_normK, _residualK, _wFfnNorm[layer], _bFfnNorm?[layer], k);
                _gpu.RecordBarrier();
            }
            else
            {
                // + residual (whole buffer), then residualK = hiddenK for the FFN.
                _gpu.AddInPlace(_hiddenK, _residualK);
                _gpu.RecordBarrier();
                _gpu.RecordComputeCopy(_residualK, _hiddenK);
                _gpu.RecordBarrier();

                // ffn RmsNorm: all k rows of [K][embDim] in one batched dispatch (bit-identical to
                // the per-token K-loop).
                NormRows(_normK, _hiddenK, _wFfnNorm[layer], _bFfnNorm?[layer], k);
                _gpu.RecordBarrier();
            }

            if (_gatelessFfn)
            {
                // Non-gated FFN (GpuDenseFfn's batched twin): up (+b_up) -> GELU/xIELU -> down (+b_down).
                _gpu.MatMulBatched(_ffnUpK, _wUp[layer], _normK, k, WeightDType(_wUp[layer]), allowInt8);
                _gpu.RecordBarrier();
                if (_bFfnUp is not null)
                {
                    _gpu.AddRowBroadcastInPlace(_ffnUpK, _bFfnUp[layer], k, _intermDim);
                    _gpu.RecordBarrier();
                }
                if (_xielu)
                    _gpu.XieluInPlace(_ffnUpK, k * _intermDim, _hp.XieluAlphaN![layer], _hp.XieluAlphaP![layer],
                        _hp.XieluBeta![layer], _hp.XieluEps![layer]);
                else
                    _gpu.VisionGeluInPlace(_ffnUpK);
                _gpu.RecordBarrier();
                _gpu.MatMulBatched(_hiddenK, _wDown[layer], _ffnUpK, k, WeightDType(_wDown[layer]), allowInt8);
                _gpu.RecordBarrier();
                if (_bFfnDown is not null)
                {
                    _gpu.AddRowBroadcastInPlace(_hiddenK, _bFfnDown[layer], k, embDim);
                    _gpu.RecordBarrier();
                }
            }
            else
            {
                // gate/up: batched. SiLuMul over the whole [K][ffnDim] buffer. down: batched.
                _gpu.MatMulBatched(_ffnGateK, _wGate[layer], _normK, k, WeightDType(_wGate[layer]), allowInt8);
                _gpu.MatMulBatched(_ffnUpK, _wUp[layer], _normK, k, WeightDType(_wUp[layer]), allowInt8);
                _gpu.RecordBarrier();
                if (_hp.FfnActivation == FfnActivation.GeluApprox)   // [K*ffnDim] elementwise, K-agnostic
                    _gpu.GeluTanhMul(_ffnGateK, _ffnUpK);
                else
                    _gpu.SiLuMul(_ffnGateK, _ffnUpK);
                _gpu.RecordBarrier();
                _gpu.MatMulBatched(_hiddenK, _wDown[layer], _ffnGateK, k, WeightDType(_wDown[layer]), allowInt8);
                _gpu.RecordBarrier();
            }

            // Sandwich norm: post-FFN RmsNorm over all k rows BEFORE the residual add.
            if (_wPostFfwNorm is not null)
            {
                _gpu.RmsNormBatched(_hiddenK, _hiddenK, _wPostFfwNorm[layer], embDim, k, _hp.RmsNormEps);
                _gpu.RecordBarrier();
            }

            // Granite/MiniCPM: scale the sublayer output before it joins the residual stream.
            if (_hp.ResidualScale != 1f)
            {
                _gpu.ScaleInPlace(_hiddenK, _hp.ResidualScale);
                _gpu.RecordBarrier();
            }

            if (_hp.UseParallelResidual)
            {
                _gpu.AddInPlace(_hiddenK, _parAttnOutK!);
                _gpu.RecordBarrier();
            }
            _gpu.AddInPlace(_hiddenK, _residualK);
            _gpu.RecordBarrier();
        }
    }

    /// <summary>
    /// Runs one batched prefill chunk of <paramref name="k"/> tokens (k ≤
    /// <see cref="MaxBatchVerifyK"/>) at positions [<paramref name="startPos"/>,
    /// <paramref name="startPos"/> + k) through <see cref="RecordBatchedTrunk"/>, reading each
    /// weight matrix from VRAM once for all k tokens instead of once per token.
    ///
    /// <para>When <paramref name="wantLogits"/> is false (every chunk but the last) this skips the
    /// final norm, the output projection AND the download entirely: prefill discards intermediate
    /// positions' logits, and <c>output.weight</c> is the largest matmul in the model
    /// (vocab × embDim), so computing it for positions nobody reads is pure waste. The last chunk
    /// projects its final row only — one single-row matvec, not k.</para>
    /// </summary>
    // `scoped` on tokens: the returned span is the _logitsBuf field, never a view over the
    // caller's (stack-allocated) chunk buffer. Without it the compiler must assume the return
    // could alias the input and rejects the call site (CS9080).
    private ReadOnlySpan<float> PrefillBatchedChunk(scoped ReadOnlySpan<int> tokens, int startPos, int k, bool wantLogits,
        int promptBase = 0, int snapWStart = -1, int snapW = 0)
    {
        // withLogits: false — prefill returns only the LAST row's logits, and does so through the
        // single-token _logits tail below, never _logitsK.
        EnsureBatchVerifyScratch(k, withLogits: false);
        // allowInt8: false — prefill's logits SELECT the first generated token, so a flipped argmax
        // changes the whole completion (unlike spec-verify, where it only rejects a draft). The FP
        // batched shader still reads each weight row once per chunk, so the weight-bandwidth win —
        // which is the entire point of batching here — is unaffected; only the activation precision
        // differs. Measured: int8 flipped the argmax on 2 of 6 short prompts, where near-tied
        // out-of-distribution logits are within the ~0.5% activation noise.
        RecordBatchedTrunk(tokens, startPos, k, allowInt8: false, allowFlashAttention: !DisableFlashAttention,
            promptBase: promptBase, snapWStart: snapWStart, snapW: snapW);

        if (!wantLogits)
        {
            _gpu.EndRecordAndSubmit();
            _kvLength = Math.Max(_kvLength, startPos + k);
            return default;
        }

        // Last row only: gather it into the single-token _hidden, then reuse the exact final-norm +
        // output-projection + download tail that Forward uses, so the returned logits are produced
        // by the same shaders (and are bit-identical to the per-token path's last step).
        const int f32 = sizeof(float);
        _gpu.RecordComputeCopyRegion(_hidden, 0, _hiddenK, (long)(k - 1) * _embDim * f32, (long)_embDim * f32);
        _gpu.RecordBarrier();
        OutputNormInPlace(_hidden, 1);
        _gpu.RecordBarrier();
        GpuMatMul(_logits, _wOutput, _hidden);
        AddLogitBias(_logits, 1);
        if (_hp.LogitScale != 1f)
        {
            _gpu.RecordBarrier();
            _gpu.ScaleInPlace(_logits, _hp.LogitScale);
        }

        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_logits, _logitsBuf.Length);
        _gpu.EndRecordAndSubmit();
        _gpu.ReadFromStaging(_logitsBuf);
        GuardFiniteLogits();

        _kvLength = Math.Max(_kvLength, startPos + k);
        return _logitsBuf;
    }

    /// <summary>
    /// KvAppend the single-token K/V in <see cref="_k"/>/<see cref="_v"/> at <paramref name="position"/>
    /// then run causal attention into <see cref="_attnOut"/> for that token (seqLen = position+1).
    /// Dispatches the matching KV-store shaders for the active <see cref="_kvDType"/> (fp32 / bf16 /
    /// q8_0) — identical to the single-query <see cref="Forward"/> non-TQ branches. TurboQuant is
    /// excluded by <see cref="SupportsBatchVerify"/>, so the TQ path is unreachable here.
    /// </summary>
    private void BatchVerifyAppendAttend(int layer, int position, uint window = 0u)
    {
        int kvDim = _numKvHeads * _headDim;
        uint seqLen = (uint)(position + 1);

        if (_kvDType == DType.BFloat16)
        {
            _gpu.KvAppendBf16(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                (uint)kvDim, (uint)position, (uint)_maxSeqLen);
            _gpu.RecordBarrier();
            if (UseSplitKvDecodeQuantKv(position))
                AttentionSplitKvQuantKv(1, _q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                    _splitKvPartialO!, _splitKvPartialMeta!,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, seqLen, (uint)_maxSeqLen, window: window);
            else
                _gpu.AttentionBf16(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                    _attnScoresScratch,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, seqLen, (uint)_maxSeqLen, window: window);
        }
        else if (_kvDType == DType.Q8_0)
        {
            _gpu.KvAppendQ8_0(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                (uint)kvDim, (uint)position, (uint)_maxSeqLen);
            _gpu.RecordBarrier();
            if (UseSplitKvDecodeQuantKv(position))
                AttentionSplitKvQuantKv(2, _q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                    _splitKvPartialO!, _splitKvPartialMeta!,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, seqLen, (uint)_maxSeqLen, window: window);
            else
                _gpu.AttentionQ8_0(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                    _attnScoresScratch,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, seqLen, (uint)_maxSeqLen, window: window);
        }
        else
        {
            _gpu.KvAppend(_k, _v, _gpuKCache[layer], _gpuVCache[layer],
                (uint)kvDim, (uint)position, (uint)_maxSeqLen);
            _gpu.RecordBarrier();
            if (UseSplitKvDecodeFp32(position))
                AttentionSplitKvAuto(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                    _splitKvPartialO!, _splitKvPartialMeta!,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, seqLen, (uint)_maxSeqLen, window: window);
            else
                _gpu.Attention(_q, _gpuKCache[layer], _gpuVCache[layer], _attnOut,
                    _attnScoresScratch,
                    (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, seqLen, (uint)_maxSeqLen, window: window);
        }
        _gpu.RecordBarrier();
    }

    /// <summary>
    /// Lazily allocate the batched [K][dim] trunk scratch for <paramref name="k"/> tokens, and
    /// optionally the [K][vocab] logits pair. Freed in <see cref="Dispose"/>.
    /// </summary>
    /// <param name="k">Tokens in the pass. Bounded by <see cref="MaxBatchVerifyK"/> for verify, by
    /// <see cref="MaxPrefillChunk"/> for prefill.</param>
    /// <param name="withLogits">
    /// Whether this pass reads all k rows' logits. <b>True only for speculative-decode verify.</b>
    /// Batched prefill returns the last row's logits through the single-token <c>_logits</c> path,
    /// so it never touches <c>_logitsK</c> — and that buffer is <c>k × vocab</c>, by far the largest
    /// in the set. Allocating it unconditionally was harmless while k was pinned at 16; once the
    /// prefill chunk is free to follow a wider Path 2 tile it would dominate the scratch (at k=256
    /// and a 49k vocab, 50 MiB of VRAM plus 50 MiB of host array, per chunk, unused).
    /// </param>

    /// <summary>
    /// Fail loudly if the GPU produced non-finite logits, instead of letting them reach the sampler.
    /// </summary>
    /// <remarks>
    /// <para><b>Why this exists.</b> Gemma 4 E4B q4_0 on Vulkan returns 262144 non-finite logits and
    /// decodes to <c>&lt;pad&gt;</c> forever, while the CPU path on the same weights produces a real
    /// token. Nothing detected it: argmax over NaNs yields index 0, index 0 is a valid token id, and
    /// generation proceeds looking merely stupid rather than broken. Three tests sat green on this
    /// for as long as the model file happened to be absent.</para>
    ///
    /// <para><b>This is not a fix for that defect and does not claim to be.</b> The root cause is not
    /// yet identified — a headDim=512 hypothesis was raised and then weakened, because the attention
    /// shaders inspected use grid-stride loops and runtime head-dim bounds. What this does is convert
    /// a silent wrong answer into a diagnosable failure, which is worth having independently of the
    /// cause, and which will catch the next bug of the same class too.</para>
    ///
    /// <para>Cost is one pass over the logits per forward — negligible beside the matmul that
    /// produced them, and only on the GPU path. The expensive full count runs only once, on the
    /// failure path.</para>
    /// </remarks>
    private void GuardFiniteLogits()
    {
        var logits = _logitsBuf;
        for (int i = 0; i < logits.Length; i++)
        {
            if (float.IsFinite(logits[i])) continue;

            int bad = 0;
            for (int j = 0; j < logits.Length; j++)
                if (!float.IsFinite(logits[j])) bad++;

            throw new InvalidOperationException(
                $"Vulkan produced {bad} non-finite logit(s) of {logits.Length} "
                + $"(first at index {i}, headDim={_headDim}). "
                + "Generation would silently decode padding. Re-run with -g 0 (CPU); "
                + "see docs/cpu-architecture-kernel-opportunities.md (Gemma4 Vulkan defect).");
        }
    }

    private void EnsureBatchVerifyScratch(int k, bool withLogits)
    {
        // EXACT sizing (not grow-only): BatchVerifyBatched passes the WHOLE [k][dim] buffers to
        // MatMulBatched, which derives rows/cols = ElementCount/nTok. A grow-only guard (>=) would
        // reuse an OVERSIZED buffer when a later step has smaller k (k shrinks to 2/3 at the
        // generation tail, or on a partial prompt-lookup match) → wrong rows/cols → garbage logits
        // (or an ArgumentException if k doesn't divide the oversized count). Mirror CUDA's exact
        // `_decodeLogitsCapacity == n` sizing. (Was `>=` — a latent crash/divergence in #308.)
        if (_bvK == k)
        {
            // Trunk buffers are right. Add the logits pair if this caller needs it and a previous
            // (prefill) caller at the same k did not allocate it.
            if (withLogits && _logitsKBuf is null)
            {
                _logitsK = _gpu.Allocate(TensorShape.D1((long)k * _hp.VocabSize));
                _logitsKBuf = new float[k * _hp.VocabSize];
            }
            return;
        }
        if (_bvK > 0) FreeBatchVerifyScratch(); // free the prior generation (any size)

        int qDim = _numHeads * _headDim;
        int kvDim = _numKvHeads * _headDim;
        int ffnDim = ComputeFfnScratchDim(_isMoE, _intermDim, _expertDim);

        // Track each allocation so a mid-way throw (e.g. OOM on a later buffer) frees the
        // partial set instead of leaking it (the fields would otherwise hold live-but-orphaned
        // tensors with _bvK==0).
        var allocated = new List<Tensor>(10);
        Tensor Alloc(long n) { var t = _gpu.Allocate(TensorShape.D1(n)); allocated.Add(t); return t; }
        try
        {
            _hiddenK = Alloc((long)k * _embDim);
            _residualK = Alloc((long)k * _embDim);
            if (_hp.UseParallelResidual) _parAttnOutK = Alloc((long)k * _embDim);
            _normK = Alloc((long)k * _embDim);
            _qK = Alloc((long)k * qDim);
            _kK = Alloc((long)k * kvDim);
            _vK = Alloc((long)k * kvDim);
            _attnOutK = Alloc((long)k * qDim);
            _ffnGateK = Alloc((long)k * ffnDim);
            _ffnUpK = Alloc((long)k * ffnDim);
            if (withLogits)
            {
                _logitsK = Alloc((long)k * _hp.VocabSize);
                _logitsKBuf = new float[k * _hp.VocabSize]; // verify k ≤ 16, vocab small → fits int
            }
            else
            {
                // Leave _logitsK holding the freed handle from the previous generation; _logitsKBuf
                // is the liveness flag FreeBatchVerifyScratch and the k-match path above both read.
                _logitsKBuf = null;
            }
            _bvK = k;
        }
        catch
        {
            foreach (var t in allocated) _gpu.Free(t);
            _bvK = 0; // fields hold freed tensors; next call (re)allocates, Dispose skips (_bvK==0)
            throw;
        }
    }

    // Called only when fully allocated (_bvK > 0); the trunk tensors are non-null here. A partial
    // allocation that threw is freed in EnsureBatchVerifyScratch's catch, not here (the fields
    // would be null/freed). Free dereferences tensor.Handle, so it is NOT null-safe — which is why
    // _logitsK is freed only when _logitsKBuf proves the pair was actually allocated.
    /// <summary>STINGRAY_VULKAN_DECODE_ATTN_GQA=0 keeps the original one-key-per-thread split-KV partial kernel (rollback switch).</summary>
    private static readonly bool SplitKvGqaEnabled = Environment.GetEnvironmentVariable("STINGRAY_VULKAN_DECODE_ATTN_GQA") != "0";

    /// <summary>
    /// Whether fp32-KV decode attention at <paramref name="position"/> takes the split-KV path. Above <see cref="SplitKvMinPosition"/> positions it always does (when enabled and the
    /// partial buffers exist); at or below it only when the GQA-group kernel can serve the shape, because that kernel is faster than the original single-workgroup-per-head
    /// kernel at every length (one split at up to 256 keys), while the original split-KV kernel is not worth its second dispatch there.
    /// </summary>
    private bool UseSplitKvDecodeFp32(int position) =>
        _splitKvEnabled && _headDim % 32 == 0 && _splitKvPartialO is not null
        && (position + 1 > SplitKvMinPosition
            || (SplitKvGqaEnabled && VulkanBackend.SupportsSplitKvGqa((uint)_numHeads, (uint)_numKvHeads, (uint)_headDim)));

    /// <summary>
    /// Split-KV decode attention for fp32 KV: the GQA-group partial kernel when the shape is supported (head_dim 64/128, 1-4 query heads per KV head),
    /// else the original kernel. Same partial buffers and combine pass either way.
    /// </summary>
    private void AttentionSplitKvAuto(Tensor q, Tensor kCache, Tensor vCache, Tensor output, Tensor partialO, Tensor partialMeta,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen, uint window = 0u)
    {
        if (SplitKvGqaEnabled && VulkanBackend.SupportsSplitKvGqa(numHeads, numKvHeads, headDim))
            _gpu.AttentionSplitKvGqa(q, kCache, vCache, output, partialO, partialMeta, numHeads, numKvHeads, headDim, seqLen, maxSeqLen, window);
        else
            _gpu.AttentionSplitKv(q, kCache, vCache, output, partialO, partialMeta, numHeads, numKvHeads, headDim, seqLen, maxSeqLen, window);
    }

    /// <summary>
    /// Whether bf16/q8_0-KV decode attention at <paramref name="position"/> takes the split-KV path: above <see cref="SplitKvMinPosition"/> as before, and (like fp32) at every length
    /// when the GQA-group kernel serves the shape, so the quantised caches get the same coalesced single-split kernel for short contexts.
    /// </summary>
    private bool UseSplitKvDecodeQuantKv(int position) =>
        _splitKvEnabled && _headDim % 32 == 0 && _splitKvPartialO is not null
        && (position + 1 > SplitKvMinPosition
            || (SplitKvGqaEnabled && VulkanBackend.SupportsSplitKvGqa((uint)_numHeads, (uint)_numKvHeads, (uint)_headDim)));

    /// <summary>Split-KV decode attention for a fp16-packed (<paramref name="kvFormat"/> 1) or q8_0 (2) KV cache: the GQA-group kernel when the shape is supported, else the original per-head kernel.</summary>
    private void AttentionSplitKvQuantKv(int kvFormat, Tensor q, Tensor kCache, Tensor vCache, Tensor output, Tensor partialO, Tensor partialMeta,
        uint numHeads, uint numKvHeads, uint headDim, uint seqLen, uint maxSeqLen, uint window = 0u)
    {
        if (SplitKvGqaEnabled && VulkanBackend.SupportsSplitKvGqa(numHeads, numKvHeads, headDim))
            _gpu.AttentionSplitKvGqa(q, kCache, vCache, output, partialO, partialMeta, numHeads, numKvHeads, headDim, seqLen, maxSeqLen, window, kvFormat: kvFormat);
        else if (kvFormat == 1)
            _gpu.AttentionSplitKvBf16(q, kCache, vCache, output, partialO, partialMeta, numHeads, numKvHeads, headDim, seqLen, maxSeqLen, window);
        else
            _gpu.AttentionSplitKvQ8(q, kCache, vCache, output, partialO, partialMeta, numHeads, numKvHeads, headDim, seqLen, maxSeqLen, window);
    }

    /// <summary>
    /// Records the batched flash attention for a chunk of <paramref name="k"/> queries. The flash kernel holds one accumulator per query in
    /// registers, so it serves at most <see cref="VulkanBackend.FlashAttentionMaxQueries"/> queries per dispatch; a larger prefill chunk
    /// (the prefill-sized quantized GEMM path) is therefore run as slices of that many queries. Each slice copies its rows of Q into a small
    /// scratch, runs the same kernel with <c>basePos + sliceStart</c> (K/V for the whole chunk are already appended and the kernel's causal
    /// mask is relative to <c>basePos</c>, so query <c>i</c> still attends over <c>[0, startPos + i]</c>), and copies its output rows back.
    /// Falling back instead to the per-(head, query) <c>AttentionBatched</c> kernel re-streams the whole K/V cache for every query and was
    /// measured to cost about 12 s of a 19 s, 493-token prefill (Qwen3-4B, Vega 8).
    /// </summary>
    private void RecordBatchedFlashAttention(int layer, int startPos, int k, bool kvBf16)
    {
        int cap = VulkanBackend.FlashAttentionMaxQueries;
        if (!kvBf16 && k > cap && _gpu.SupportsFlashPrefillGqa((uint)_numHeads, (uint)_numKvHeads, (uint)_headDim))
        {
            _gpu.AttentionFlashPrefillGqa(_qK, _gpuKCache[layer], _gpuVCache[layer], _attnOutK, (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, (uint)startPos, k);
            return;
        }
        if (k <= cap)
        {
            _gpu.AttentionBatchedFlash(_qK, _gpuKCache[layer], _gpuVCache[layer], _attnOutK,
                (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, (uint)startPos, k, (uint)_maxSeqLen, kvBf16: kvBf16);
            return;
        }
        int qDim = _numHeads * _headDim;
        long rowBytes = (long)qDim * sizeof(float);
        _flashQSlice ??= _gpu.Allocate(TensorShape.D1((long)cap * qDim));
        _flashOutSlice ??= _gpu.Allocate(TensorShape.D1((long)cap * qDim));
        for (int i0 = 0; i0 < k; i0 += cap)
        {
            int take = Math.Min(cap, k - i0);
            _gpu.RecordComputeCopyRegion(_flashQSlice, 0, _qK, i0 * rowBytes, take * rowBytes);
            _gpu.RecordBarrier();
            _gpu.AttentionBatchedFlash(_flashQSlice, _gpuKCache[layer], _gpuVCache[layer], _flashOutSlice,
                (uint)_numHeads, (uint)_numKvHeads, (uint)_headDim, (uint)(startPos + i0), take, (uint)_maxSeqLen, kvBf16: kvBf16);
            _gpu.RecordBarrier();
            _gpu.RecordComputeCopyRegion(_attnOutK, i0 * rowBytes, _flashOutSlice, 0, take * rowBytes);
            _gpu.RecordBarrier();
        }
    }

    private void FreeBatchVerifyScratch()
    {
        _gpu.Free(_hiddenK); _gpu.Free(_residualK); _gpu.Free(_normK);
        if (_parAttnOutK is not null) { _gpu.Free(_parAttnOutK); _parAttnOutK = null; }
        _gpu.Free(_qK); _gpu.Free(_kK); _gpu.Free(_vK); _gpu.Free(_attnOutK);
        if (_flashQSlice is not null) { _gpu.Free(_flashQSlice); _flashQSlice = null; }
        if (_flashOutSlice is not null) { _gpu.Free(_flashOutSlice); _flashOutSlice = null; }
        _gpu.Free(_ffnGateK); _gpu.Free(_ffnUpK);
        if (_logitsKBuf is not null) _gpu.Free(_logitsK);
        _logitsKBuf = null;
        _bvK = 0;
    }

    private void GpuDenseFfn(int layer)
    {
        if (_gatelessFfn)
        {
            // ForwardPass.DenseFfn's non-gated branch: the up bias goes INSIDE the GELU.
            GpuMatMul(_dnUp, _wUp[layer], _normBuf);
            _gpu.RecordBarrier();
            if (_bFfnUp is not null)
            {
                _gpu.AddRowBroadcastInPlace(_dnUp, _bFfnUp[layer], 1, _intermDim);
                _gpu.RecordBarrier();
            }
            if (_xielu)
                _gpu.XieluInPlace(_dnUp, _intermDim, _hp.XieluAlphaN![layer], _hp.XieluAlphaP![layer],
                    _hp.XieluBeta![layer], _hp.XieluEps![layer]);
            else
                _gpu.VisionGeluInPlace(_dnUp);   // tanh GELU, as SimdKernels.GeluInPlace
            _gpu.RecordBarrier();
            GpuMatMul(_hidden, _wDown[layer], _dnUp);
            if (_bFfnDown is not null)
            {
                _gpu.RecordBarrier();
                _gpu.AddRowBroadcastInPlace(_hidden, _bFfnDown[layer], 1, _embDim);
            }
            return;
        }

        GpuMatMul(_dnGate, _wGate[layer], _normBuf);
        GpuMatMul(_dnUp, _wUp[layer], _normBuf);
        _gpu.RecordBarrier();
        _gpu.TimestampMark("gate_up");

        // SwiGLU, or GEGLU (tanh GELU) for the Gemma family — ForwardPass.DenseFfn's choice.
        if (_hp.FfnActivation == FfnActivation.GeluApprox)
            _gpu.GeluTanhMul(_dnGate, _dnUp);
        else
            _gpu.SiLuMul(_dnGate, _dnUp);
        _gpu.RecordBarrier();
        _gpu.TimestampMark("silu");

        GpuMatMul(_hidden, _wDown[layer], _dnGate);
    }

    /// <summary>
    /// glm4moe / DeepSeek-V3 routing (ForwardPass.RouteExperts): <paramref name="probs"/> are sigmoid probabilities; experts are SELECTED by
    /// probs + bias but WEIGHTED by the unbiased probs, optionally renormalised over the chosen k.
    /// </summary>
    private void SelectTopKWithBias(float[] probs, float[]? bias, int k, Span<int> selected, Span<float> weights)
    {
        int n = probs.Length;
        for (int ki = 0; ki < k; ki++)
        {
            int best = 0; float bestVal = float.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                bool taken = false;
                for (int j = 0; j < ki; j++) if (selected[j] == i) { taken = true; break; }
                float score = probs[i] + (bias is not null ? bias[i] : 0f);
                if (!taken && score > bestVal) { bestVal = score; best = i; }
            }
            selected[ki] = best;
            weights[ki] = probs[best];
        }
        if (_hp.NormalizeMoeTopKWeights && k > 1)
        {
            float sum = 0;
            for (int i = 0; i < k; i++) sum += weights[i];
            if (sum > 0) for (int i = 0; i < k; i++) weights[i] /= sum;
        }
    }

    /// <summary>
    /// Attention-kernel window for a Llama 4 chunked layer: the kernels read the last <c>window</c> keys, and a query at <paramref name="position"/>
    /// may read from the start of its chunk, which is <c>position % chunk + 1</c> keys. 0 (full causal) for every other layer.
    /// </summary>
    private uint ChunkWindow(int layer, int position) =>
        _hp.ChunkWindowCode(layer) is < -1 and int code ? (uint)(position % -code + 1) : 0u;

    private void AddLogitBias(Tensor logits, int rows)
    {
        if (_bOutput is null) return;
        _gpu.RecordBarrier();
        _gpu.AddRowBroadcastInPlace(logits, _bOutput, rows, _hp.VocabSize);
    }

    private void GpuMoeFfn(int layer)
    {
        int numActive = _hp.NumActiveExperts;

        GpuMatMul(_routerLogits!, _wGateInp![layer], _normBuf);
        bool shexpGated = _hasSharedExpert && _wGateInpShexp is not null;
        if (shexpGated) GpuMatMul(_shexpGateLogit!, _wGateInpShexp![layer], _normBuf);
        _gpu.RecordBarrier();
        bool selectionBias = _hp.ExpertGatingFunc == 2 && !_hp.UseSigmoidGating;
        if (_hp.UseSigmoidGating || selectionBias)
            _gpu.Sigmoid(_routerLogits!);
        else
            _gpu.Softmax(_routerLogits!);
        _gpu.EndRecordAndSubmit();
        _gpu.Download(_routerLogits!, _routerBuf!);
        float shexpScale = 1f;
        if (shexpGated)
        {
            // qwen2moe: out *= sigmoid(ffn_gate_inp_shexp . x), same as ForwardPass.ScaleBySharedGate.
            _gpu.Download(_shexpGateLogit!, _shexpGateBuf!);
            shexpScale = 1f / (1f + MathF.Exp(-_shexpGateBuf![0]));
        }

        Span<int> selectedExperts = stackalloc int[numActive];
        Span<float> expertWeights = stackalloc float[numActive];
        if (selectionBias)
            SelectTopKWithBias(_routerBuf!, _expProbsB![layer], numActive, selectedExperts, expertWeights);
        else
            SelectTopK(_routerBuf!, numActive, selectedExperts, expertWeights, _hp.NormalizeMoeTopKWeights);
        if (_hp.ExpertWeightsScale != 1f)
            for (int i = 0; i < numActive; i++) expertWeights[i] *= _hp.ExpertWeightsScale;

        _gpu.BeginRecord();

        if (_hasSharedExpert)
        {
            GpuMatMul(_shGate, _wGateShexp![layer], _normBuf);
            GpuMatMul(_shUp, _wUpShexp![layer], _normBuf);
            _gpu.RecordBarrier();
            _gpu.SiLuMul(_shGate, _shUp);
            _gpu.RecordBarrier();
            GpuMatMul(_moeSharedOut!, _wDownShexp![layer], _shGate);
            _gpu.RecordBarrier();
            if (shexpScale != 1f)
            {
                _gpu.ScaleInPlace(_moeSharedOut!, shexpScale);
                _gpu.RecordBarrier();
            }
        }

        _gpu.Clear(_hidden);
        _gpu.RecordBarrier();

        for (int i = 0; i < numActive; i++)
        {
            int expertIdx = selectedExperts[i];
            float expertWeight = expertWeights[i];

            GpuMatMul(_ffnGate, _wGateExps![layer][expertIdx], _normBuf);
            GpuMatMul(_ffnUp, _wUpExps![layer][expertIdx], _normBuf);
            _gpu.RecordBarrier();

            if (_hp.UseSigmoidGating)
            {
                _gpu.ScaleInPlace(_ffnGate, expertWeight);
                _gpu.ScaleInPlace(_ffnUp, expertWeight);
                _gpu.RecordBarrier();
            }

            _gpu.SiLuMul(_ffnGate, _ffnUp);
            _gpu.RecordBarrier();
            GpuMatMul(_moeExpertOut!, _wDownExps![layer][expertIdx], _ffnGate);
            _gpu.RecordBarrier();

            if (_hp.UseSigmoidGating)
                _gpu.AddInPlace(_hidden, _moeExpertOut!);
            else
                _gpu.AddScaledInPlace(_hidden, _moeExpertOut!, expertWeight);
            _gpu.RecordBarrier();
        }

        if (_hasSharedExpert)
            _gpu.AddInPlace(_hidden, _moeSharedOut!);
    }

    private void EmbedToken(int token)
    {
        // Dequantize embedding row on CPU, upload to GPU
        var info = _model.FindTensor("token_embd.weight")!.Value;
        var data = _model.GetTensorData(info);
        int bytesPerRow = (_embDim / DTypeInfo.BlockSize(info.DType)) * DTypeInfo.BytesPerBlock(info.DType);
        int rowOffset = token * bytesPerRow;

        var embedding = new float[_embDim];
        Dequantize.ToFloat32(
            data.Slice(rowOffset, bytesPerRow),
            embedding, info.DType, _embDim);

        UploadToExisting(_hidden, embedding);
    }

    private void UploadToExisting(Tensor gpuTensor, ReadOnlySpan<float> data)
    {
        ulong byteSize = (ulong)(data.Length * sizeof(float));
        using var staging = GpuBuffer.CreateStaging(_gpu, byteSize,
            Vortice.Vulkan.VkBufferUsageFlags.TransferSrc);
        float* mapped = (float*)staging.Map();
        data.CopyTo(new Span<float>(mapped, data.Length));
        staging.Unmap();

        // Copy staging → device buffer via command buffer
        var vkd = _gpu.Vkd;
        var cmd = _gpu.TransferCmd;
        Vortice.Vulkan.VkCommandBufferBeginInfo beginInfo = new()
        {
            flags = Vortice.Vulkan.VkCommandBufferUsageFlags.OneTimeSubmit,
        };
        vkd.vkBeginCommandBuffer(cmd, &beginInfo).CheckResult();

        Vortice.Vulkan.VkBufferCopy region = new() { size = byteSize };
        vkd.vkCmdCopyBuffer(cmd, staging.Buffer, _gpu.GetBuffer(gpuTensor).Buffer, 1, &region);

        vkd.vkEndCommandBuffer(cmd).CheckResult();
        Vortice.Vulkan.VkSubmitInfo submit = new()
        {
            commandBufferCount = 1,
            pCommandBuffers = &cmd,
        };
        var fence = _gpu.Fence;
        vkd.vkResetFences(1, &fence).CheckResult();
        vkd.vkQueueSubmit(_gpu.ComputeQueue, 1, &submit, fence).CheckResult();
        vkd.vkWaitForFences(1, &fence, true, ulong.MaxValue).CheckResult();
    }

    /// <summary>Record a buffer copy into the current command buffer (must be in recording mode).</summary>
    private void CopyBuffer(Tensor dst, Tensor src)
    {
        _gpu.RecordComputeCopy(dst, src);
    }

    /// <summary>Copy a sub-region from src to dst (both in VRAM).</summary>
    private void CopyBufferRegion(Tensor dst, long dstOffsetBytes, Tensor src, long srcOffsetBytes, long sizeBytes)
    {
        _gpu.RecordComputeCopyRegion(dst, dstOffsetBytes, src, srcOffsetBytes, sizeBytes);
    }

    // Track quantization type per weight tensor for MatMul dispatch
    private readonly Dictionary<nint, DType> _weightDTypes = new();

    /// <summary>
    /// Pre-attention / pre-FFN norm over <paramref name="rows"/> contiguous [embDim] rows: RMSNorm,
    /// or LayerNorm (+ its bias, or a zero bias) when <see cref="ModelHyperparams.UsesLayerNorm"/>
    /// (StableLM, Cohere, GPT-2/NeoX, StarCoder2) — the same choice ForwardPass.FastNorm makes.
    /// </summary>
    private void NormRows(Tensor output, Tensor x, Tensor weight, Tensor? bias, int rows)
    {
        if (_hp.UsesLayerNorm)
            _gpu.LayerNormGpu(output, x, weight, bias ?? _zeroEmbBias!, rows, _embDim, _hp.RmsNormEps);
        else
        {
            if (rows == 1) _gpu.RmsNorm(output, x, weight, _hp.RmsNormEps);
            else _gpu.RmsNormBatched(output, x, weight, _embDim, rows, _hp.RmsNormEps);
            if (bias is not null && _rmsNormBias)
            {
                _gpu.RecordBarrier();
                _gpu.AddRowBroadcastInPlace(output, bias, rows, _embDim);
            }
        }
    }

    /// <summary>Final norm in place. LayerNorm goes through the norm scratch and back, since its
    /// shader binds input readonly and output writeonly.</summary>
    private void OutputNormInPlace(Tensor hidden, int rows)
    {
        if (!_hp.UsesLayerNorm)
        {
            if (rows == 1) _gpu.RmsNorm(hidden, hidden, _wOutputNorm, _hp.RmsNormEps);
            else _gpu.RmsNormBatched(hidden, hidden, _wOutputNorm, _embDim, rows, _hp.RmsNormEps);
            if (_bOutputNorm is not null && _rmsNormBias)
            {
                _gpu.RecordBarrier();
                _gpu.AddRowBroadcastInPlace(hidden, _bOutputNorm, rows, _embDim);
            }
            return;
        }
        Tensor scratch = rows == 1 ? _normBuf : _normK;
        _gpu.LayerNormGpu(scratch, hidden, _wOutputNorm, _bOutputNorm ?? _zeroEmbBias!, rows, _embDim, _hp.RmsNormEps);
        _gpu.RecordBarrier();
        CopyBuffer(hidden, scratch);
    }

    /// <summary>
    /// Weighted QK RMSNorm on one token's Q or K. Per-head (Qwen3 style: a [headDim] weight,
    /// one RMS per head) or, when <see cref="ModelHyperparams.IsPerChannelQkNorm"/>, ONE RMS over
    /// the whole [heads*headDim] vector with a [heads*headDim] weight — OLMoE / OLMo2, where
    /// llama.cpp applies attn_q_norm before the per-head reshape (ForwardPass.PerChannelRmsNorm
    /// does the same on the CPU). The per-channel case used to run per-head RMS with a
    /// per-channel weight: OLMoE on Vulkan then emitted newline tokens forever (found 2026-09-26).
    /// </summary>
    private void QkNorm(Tensor data, Tensor weight, int heads)
    {
        if (_hp.IsPerChannelQkNorm)
            _gpu.HeadNorm(data, weight, 1u, (uint)(heads * _headDim), _hp.RmsNormEps, perChannelWeight: true);
        else
            _gpu.HeadNorm(data, weight, (uint)heads, (uint)_headDim, _hp.RmsNormEps, perChannelWeight: false);
    }

    /// <summary><see cref="QkNorm"/> over <paramref name="rows"/> contiguous tokens.</summary>
    private void QkNormBatched(Tensor data, Tensor weight, int heads, int rows)
    {
        if (_hp.IsPerChannelQkNorm)
            _gpu.HeadNormBatched(data, weight, 1u, (uint)(heads * _headDim), rows, _hp.RmsNormEps, perChannelWeight: true);
        else
            _gpu.HeadNormBatched(data, weight, (uint)heads, (uint)_headDim, rows, _hp.RmsNormEps, perChannelWeight: false);
    }

    private Tensor UploadWeight(string name)
    {
        var info = _model.FindTensor(name)
            ?? throw new InvalidOperationException($"Missing tensor: {name}");
        return UploadWeightData(info, _model.GetTensorData(info), info.ElementCount);
    }

    /// <summary>
    /// Upload rows [<paramref name="rowStart"/>, +<paramref name="rowCount"/>) of a 2-D weight as its
    /// own tensor. Used for fused tensors whose parts are contiguous row blocks — attn_qkv (Q, then
    /// K, then V rows: GPT-NeoX / Phi-3 converters) and fused gate+up ffn_up (gate rows first) —
    /// the same byte-offset split ForwardPass does on the CPU. Rows are whole quant blocks, so a
    /// row range is a plain byte range.
    /// </summary>
    private Tensor UploadWeightRows(string name, long rowStart, long rowCount)
    {
        var info = _model.FindTensor(name)
            ?? throw new InvalidOperationException($"Missing tensor: {name}");
        // A 1-D tensor (fused attn_qkv.bias) is a column of 1-element rows.
        long cols = info.Dimensions.Length == 1 ? 1 : info.Dimensions[0];
        long bytesPerRow = info.DType == DType.Float32
            ? cols * sizeof(float)
            : cols / DTypeInfo.BlockSize(info.DType) * DTypeInfo.BytesPerBlock(info.DType);
        var data = _model.GetTensorData(info).Slice((int)(rowStart * bytesPerRow), (int)(rowCount * bytesPerRow));
        return UploadWeightData(info, data, rowCount * cols);
    }

    private Tensor UploadWeightData(GgufTensorInfo info, ReadOnlySpan<byte> data, long elementCount)
    {
        Tensor result;
        if (info.DType == DType.Float32)
        {
            var floats = MemoryMarshal.Cast<byte, float>(data);
            result = _gpu.Upload(floats, TensorShape.D1(floats.Length));
            _weightDTypes[result.Handle] = DType.Float32;
        }
        else if (IsRawGpuQuant(info.DType))
        {
            // Upload raw quantized bytes (reinterpret as floats for storage buffer).
            // Round up: Q8_0 (34B) / Q4_0 (18B) blocks can make a non-4-multiple total.
            int floatCount = (data.Length + 3) / 4;
            var rawFloats = new float[floatCount];
            data.CopyTo(MemoryMarshal.AsBytes(rawFloats.AsSpan()));
            result = _gpu.Upload(rawFloats, TensorShape.D1(floatCount));
            _weightDTypes[result.Handle] = info.DType;
        }
        else
        {
            // Other types: dequantize to F32 on CPU
            int count = (int)elementCount;
            var f32 = new float[count];
            Dequantize.ToFloat32(data, f32, info.DType, count);
            result = _gpu.Upload(f32, TensorShape.D1(count));
            _weightDTypes[result.Handle] = DType.Float32;
        }
        return result;
    }

    private Tensor[] UploadExpertWeights(string name, int rows, int cols, int expertCount)
    {
        var tensors = new Tensor[expertCount];
        for (int expertIdx = 0; expertIdx < expertCount; expertIdx++)
            tensors[expertIdx] = UploadExpertWeight(name, rows, cols, expertIdx);
        return tensors;
    }

    private Tensor UploadTqSignPatterns(int layerIndex)
    {
        var fullSigns = new float[_numKvHeads * _headDim];
        for (int h = 0; h < _numKvHeads; h++)
        {
            var headSigns = WalshHadamard.GenerateSignPattern(_headDim, layerIndex * _numKvHeads + h);
            headSigns.CopyTo(fullSigns.AsSpan(h * _headDim));
        }

        return _gpu.Upload(fullSigns, TensorShape.D1(fullSigns.Length));
    }

    private Tensor UploadExpertWeight(string name, int rows, int cols, int expertIdx)
    {
        var info = _model.FindTensor(name)
            ?? throw new InvalidOperationException($"Missing tensor: {name}");
        var data = _model.GetTensorData(info);

        if (info.DType == DType.Float32)
        {
            int elemOffset = expertIdx * rows * cols;
            var floats = MemoryMarshal.Cast<byte, float>(data).Slice(elemOffset, rows * cols);
            var result = _gpu.Upload(floats, TensorShape.D1(floats.Length));
            _weightDTypes[result.Handle] = DType.Float32;
            return result;
        }

        int bytesPerRow = (cols / DTypeInfo.BlockSize(info.DType))
                        * DTypeInfo.BytesPerBlock(info.DType);
        int expertBytes = rows * bytesPerRow;
        int byteOffset = expertIdx * expertBytes;
        var expertData = data.Slice(byteOffset, expertBytes);

        if (IsRawGpuQuant(info.DType))
        {
            int floatCount = (expertData.Length + 3) / 4;
            var rawFloats = new float[floatCount];
            expertData.CopyTo(MemoryMarshal.AsBytes(rawFloats.AsSpan()));
            var result = _gpu.Upload(rawFloats, TensorShape.D1(floatCount));
            _weightDTypes[result.Handle] = info.DType;
            return result;
        }
        else
        {
            int count = rows * cols;
            var f32 = new float[count];
            Dequantize.ToFloat32(expertData, f32, info.DType, count);
            var result = _gpu.Upload(f32, TensorShape.D1(count));
            _weightDTypes[result.Handle] = DType.Float32;
            return result;
        }
    }

    private static void SelectTopK(ReadOnlySpan<float> logits, int k,
        Span<int> indices, Span<float> weights, bool normalize)
    {
        for (int ki = 0; ki < k; ki++)
        {
            int bestIdx = 0;
            float bestVal = float.MinValue;
            for (int i = 0; i < logits.Length; i++)
            {
                bool alreadySelected = false;
                for (int j = 0; j < ki; j++)
                {
                    if (indices[j] != i)
                        continue;

                    alreadySelected = true;
                    break;
                }

                if (!alreadySelected && logits[i] > bestVal)
                {
                    bestVal = logits[i];
                    bestIdx = i;
                }
            }

            indices[ki] = bestIdx;
            weights[ki] = bestVal;
        }

        if (!normalize || k <= 1)
            return;

        float sum = 0;
        for (int i = 0; i < k; i++)
            sum += weights[i];
        if (sum <= 0)
            return;
        for (int i = 0; i < k; i++)
            weights[i] /= sum;
    }

    /// <summary>
    /// Estimates max context when using TurboQuant compressed KV cache.
    /// TQ3 uses ~52 bytes per head per position vs 512 bytes (128 floats) for FP32.
    /// </summary>
    public static int EstimateMaxContextTq(GgufModel model, VulkanBackend gpu, ModelHyperparams hp,
        int fp32WindowSize = 256, int bits = 3)
    {
        long vramBytes = (long)gpu.VramBytes;
        int headDim = hp.HeadDim;
        int blockSize = TurboQuantOps.BlockSize(bits, headDim);

        long weightBytes = 0;
        foreach (var t in model.Tensors)
            weightBytes += EstimateGpuTensorBytes(t);

        long scratchBytes = (long)(hp.EmbeddingDim * 3 + hp.NumHeads * headDim
            + hp.NumKvHeads * headDim * 2 + hp.NumHeads * headDim
            + hp.IntermediateDim * 2 + hp.VocabSize) * sizeof(float);

        // See note on the non-TQ path: keep ≥ 2 GiB free so late weight allocations
        // (notably lm-head) stay in HBM instead of getting paged to system memory.
        long reserved = Math.Max(vramBytes / 3, 2L * 1024 * 1024 * 1024);
        long available = vramBytes - weightBytes - scratchBytes - reserved;
        if (available <= 0) available = 64L * 1024 * 1024;

        // FP32 window: 2 * layers * kvDim * sizeof(float) per position
        long fp32Bytes = 2L * hp.NumLayers * hp.NumKvHeads * headDim * sizeof(float) * fp32WindowSize;

        // TQ: 2 * layers * numKvHeads * blockSize per position
        long tqBytesPerToken = 2L * hp.NumLayers * hp.NumKvHeads * blockSize;

        long availableForTq = available - fp32Bytes;
        if (availableForTq <= 0) availableForTq = 64L * 1024 * 1024;

        int maxTqPositions = (int)(availableForTq / tqBytesPerToken);
        int maxCtx = Math.Clamp(maxTqPositions + fp32WindowSize, 512, hp.ContextLength);

        return maxCtx;
    }

    private static int EstimateMaxContext(GgufModel model, VulkanBackend gpu, ModelHyperparams hp,
        DType kvDType = DType.Float32)
    {
        long vramBytes = (long)gpu.VramBytes;

        // Estimate weight VRAM: raw quantized bytes padded to 4-byte alignment per tensor
        long weightBytes = 0;
        foreach (var t in model.Tensors)
            weightBytes += EstimateGpuTensorBytes(t);

        // Scratch buffers (F32): hidden, residual, norm, Q, K, V, attnOut, ffnGate, ffnUp, logits
        int headDim = hp.HeadDim;
        long scratchBytes = (long)(hp.EmbeddingDim * 3 + hp.NumHeads * headDim
            + hp.NumKvHeads * headDim * 2 + hp.NumHeads * headDim
            + hp.IntermediateDim * 2 + hp.VocabSize) * sizeof(float);

        // Reserve at least 2 GiB (or a third of total) for the driver, staging buffers,
        // OS/desktop compositor, GPU buffer pool reuse, and any per-allocation overhead.
        // The previous max(vram/5, 1 GiB) leaves only ~24 MiB free on a 12 GiB card for
        // Qwen3-8B at the auto-picked context — anything allocated *late* (notably the
        // 600 MiB lm-head weight) then gets mapped into system memory by the driver,
        // and the kernel reads those weights at ~30 GB/s over PCIe instead of ~400 GB/s
        // in HBM. The CUDA backend hit this hard (4 t/s on Qwen3 prefill before the fix);
        // Vulkan currently escapes only because it has no eager image-ops buffer eating
        // 2.5 GiB at construction. Same trapdoor though, so close it here too.
        long reserved = Math.Max(vramBytes / 3, 2L * 1024 * 1024 * 1024);

        long available = vramBytes - weightBytes - scratchBytes - reserved;
        if (available <= 0) available = 64L * 1024 * 1024; // minimum fallback

        // KV cache: 2 (K+V) * numLayers * ByteSize(kvDim) per token. DTypeInfo.ByteSize handles
        // every store dtype (fp32 = kvDim*4, bf16 = kvDim*2, q8_0 = (kvDim/32)*34), so use it
        // instead of BytesPerElement (which THROWS for the quantized q8_0 store, issue #325).
        // bf16 (#311) ~halves the per-token store and q8_0 (#325) ~quarters it, so the
        // auto-context buys ~2×/~4× the tokens under --kv-type bf16/q8_0 respectively.
        long bytesPerToken;
        if (hp.LayerHeadDim is { } lhd)
        {
            // Gemma 4: per-layer KV geometry (head_dim 256/512, kv_heads 8/1). Every layer is
            // allocated at full context on Vulkan (no SWA ring), so sum the per-layer K+V bytes.
            long perToken = 0;
            for (int i = 0; i < hp.NumLayers; i++)
            {
                int layerKv = hp.LayerKvHeads is { } lkv ? lkv[i] : hp.NumKvHeads;
                perToken += 2L * DTypeInfo.ByteSize(layerKv * lhd[i], kvDType);
            }
            bytesPerToken = perToken;
        }
        else
        {
            bytesPerToken = 2L * hp.NumLayers * DTypeInfo.ByteSize(hp.NumKvHeads * headDim, kvDType);
        }

        int maxCtx = (int)(available / bytesPerToken);
        maxCtx = Math.Clamp(maxCtx, 512, hp.ContextLength);

        return maxCtx;
    }

    // ── Hidden-state taps (IForwardPass contract, PR #413) ──────────────────

    /// <summary>
    /// Both the dense trunk and <see cref="ForwardGemma4"/> capture. The batched prefill trunk
    /// does not, so a tapped pass processes prompts through the per-token loop; that is the
    /// same trade the capture's submit-splitting already implies.
    /// </summary>
    public bool SupportsHiddenTaps => true;

    /// <inheritdoc/>
    public void EnableHiddenTaps(ReadOnlySpan<int> layerIds)
    {
        _taps?.Dispose();
        _taps = new HiddenTapBuffer(layerIds, _hp.NumLayers, _embDim, _maxSeqLen);
    }

    /// <inheritdoc/>
    public int HiddenTapDim => _taps?.TapDim ?? 0;

    /// <inheritdoc/>
    public ReadOnlySpan<float> HiddenTapsAt(int position) =>
        _taps is { } tb ? tb.At(position) : default;

    /// <summary>
    /// Copy this layer's output out of VRAM when the layer is tapped. The dense
    /// <see cref="Forward"/> records the whole token into one command buffer, so the capture has
    /// to close the submission to make the download host-visible and then reopen recording — the
    /// same split the Gemma 4 bisect probe uses. Untapped layers cost one predictable branch.
    /// </summary>
    private void CaptureHiddenTap(int layer, int position)
    {
        if (_taps is not { } taps) return;
        int slot = taps.SlotOf(layer);
        if (slot < 0) return;

        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(_hidden, _embDim);
        _gpu.EndRecordAndSubmit();

        _tapScratch ??= new float[_embDim];
        _gpu.ReadFromStaging(_tapScratch.AsSpan(0, _embDim));
        _tapScratch.AsSpan(0, _embDim).CopyTo(taps.RowSlot(position, slot));

        _gpu.BeginRecord();
    }

    /// <summary>
    /// Snapshot <c>_hidden</c> into <see cref="StageCapture"/> when capture is on. Splits the
    /// command buffer exactly like <see cref="CaptureHiddenTap"/> — the trunk is mid-record, so a
    /// download only becomes host-visible once the submission closes. No-op (one branch) when off.
    /// </summary>
    private void RecordStage(int layer, string stage) => RecordStageOf(_hidden, _embDim, layer, stage);

    /// <summary>Snapshot an arbitrary device buffer; see <see cref="RecordStage"/>.</summary>
    private void RecordStageOf(Tensor t, int n, int layer, string stage)
    {
        if (!StageCapture.Enabled) return;

        _gpu.RecordBarrier();
        _gpu.RecordComputeToTransferBarrier();
        _gpu.RecordDownloadToStaging(t, n);
        _gpu.EndRecordAndSubmit();

        if (_tapScratch is null || _tapScratch.Length < n) _tapScratch = new float[n];
        _gpu.ReadFromStaging(_tapScratch.AsSpan(0, n));
        StageCapture.Record("vulkan", layer, stage, _tapScratch.AsSpan(0, n));

        _gpu.BeginRecord();
    }

    public void Dispose()
    {
        // Idempotency guard (matches ForwardPass.Dispose's fix, ForwardPass.cs:6060 —
        // InferenceEngine.DisposeCore calls _fwd.Dispose() explicitly AND separately disposes
        // every item in its _owned array, which also contains this same instance
        // (InferenceEngineLoader adds it to owned[] when constructing the full-GPU-offload
        // path) — without this guard every _gpu.Free() call below runs twice, a double-free
        // that corrupts the native/VRAM heap).
        if (_disposed) return;
        _disposed = true;
        DisposeCpuPrefill();

        _taps?.Dispose();
        _gpu.Free(_hidden); _gpu.Free(_residual); _gpu.Free(_normBuf);
        if (_parAttnOut is not null) _gpu.Free(_parAttnOut);
        _gpu.Free(_q); _gpu.Free(_k); _gpu.Free(_v); _gpu.Free(_attnOut);
        _gpu.Free(_ffnGate); _gpu.Free(_ffnUp); _gpu.Free(_logits);
        if (_shScratchOwned) { _gpu.Free(_shGate); _gpu.Free(_shUp); }
        if (_dnScratchOwned) { _gpu.Free(_dnGate); _gpu.Free(_dnUp); }
        if (_shexpGateLogit is not null) _gpu.Free(_shexpGateLogit);
        if (_bOutput is not null) _gpu.Free(_bOutput);
        if (_routerLogits is not null) _gpu.Free(_routerLogits);
        if (_moeSharedOut is not null) _gpu.Free(_moeSharedOut);
        if (_moeExpertOut is not null) _gpu.Free(_moeExpertOut);

        for (int i = 0; i < _residentLayers; i++)
        {
            // Gemma 4 shared-KV tail layers (issue #351) never loaded attn_k/attn_v/attn_k_norm —
            // those array slots are null. Guard the frees (_gpu.Free dereferences the Tensor).
            bool kvShared = _hp.KvSourceLayer is { } ksl && ksl[i] >= 0;

            _gpu.Free(_wAttnNorm[i]);
            // Falcon/gpt-oss fallback (see UploadWeight above) can alias _wFfnNorm[i] to the
            // same handle as _wAttnNorm[i] — only free it once.
            if (_wFfnNorm[i].Handle != _wAttnNorm[i].Handle) _gpu.Free(_wFfnNorm[i]);
            _gpu.Free(_wq[i]);
            if (_wk[i] is not null) _gpu.Free(_wk[i]);
            // Gemma 4 k_eq_v global layers have no attn_v (V reuses raw K) — _wv[i] is null.
            if (_wv[i] is not null) _gpu.Free(_wv[i]);
            _gpu.Free(_wo[i]);
            if (IsMoeLayer(i))
            {
                _gpu.Free(_wGateInp![i]);
                foreach (var t in _wGateExps![i]) _gpu.Free(t);
                foreach (var t in _wUpExps![i]) _gpu.Free(t);
                foreach (var t in _wDownExps![i]) _gpu.Free(t);
                if (_hasSharedExpert)
                {
                    _gpu.Free(_wGateShexp![i]);
                    if (_wGateInpShexp?[i] is { } gis) _gpu.Free(gis);
                    _gpu.Free(_wUpShexp![i]);
                    _gpu.Free(_wDownShexp![i]);
                }
            }
            else
            {
                if (_wGate[i] is not null) _gpu.Free(_wGate[i]);
                _gpu.Free(_wUp[i]); _gpu.Free(_wDown[i]);
                if (_bFfnUp is not null) { _gpu.Free(_bFfnUp[i]); _gpu.Free(_bFfnDown![i]); }
            }

            if (_hasAttnBias)
            {
                _gpu.Free(_bq![i]);
                // Shared-KV layers carry no K/V bias (the upload is guarded the same way) — slots
                // are null. Guard symmetrically so a future biased shared-KV GGUF won't NRE here.
                if (_bk![i] is not null) _gpu.Free(_bk[i]);
                if (_bv![i] is not null) _gpu.Free(_bv[i]);
                if (_hasAttnOutputBias) _gpu.Free(_bo![i]);
            }

            if (_hasQkNorm && !_hp.UseL2QkNorm)
            {
                if (_isGemma4)
                {
                    _gpu.Free(_wQNormG4![i]);
                    // Shared-KV layers carry no attn_k_norm (slot is null).
                    if (!kvShared) _gpu.Free(_wKNormG4![i]);
                }
                else
                {
                    _gpu.Free(_wqNorm![i]); _gpu.Free(_wkNorm![i]);
                }
            }

            // Gemma 4 sandwich-norm weights.
            if (_wPostAttnNorm is not null) _gpu.Free(_wPostAttnNorm[i]);
            if (_wPostFfwNorm is not null) _gpu.Free(_wPostFfwNorm[i]);

            // Gemma 4 PLE per-layer weights (issue #351).
            if (_hasPle)
            {
                _gpu.Free(_gpuInpGate![i]);
                _gpu.Free(_gpuPleProj![i]);
                _gpu.Free(_gpuPlePostNorm![i]);
            }
        }
        _gpu.Free(_wOutputNorm);
        if (_gpuPosEmbd is not null) { _gpu.Free(_gpuPosEmbd); _gpu.Free(_posRow!); }
        if (_mropePairPos is not null) _gpu.Free(_mropePairPos);
        if (_deepstack is not null) foreach (var t in _deepstack) _gpu.Free(t);
        if (_ropeFactors is not null) _gpu.Free(_ropeFactors);
        if (_wOutput.Handle != _gpuEmbedding.Handle)
            _gpu.Free(_wOutput);
        _gpu.Free(_gpuEmbedding);

        for (int i = 0; i < _residentLayers; i++)
        {
            // Shared-KV tail layers (issue #351) alias the source layer's handles — the source
            // owns and frees them, so skip the alias to avoid a double-free.
            if (_kvAliasedLayers.Contains(i)) continue;
            _gpu.Free(_gpuKCache[i]);
            _gpu.Free(_gpuVCache[i]);
        }

        if (_tqEnabled)
        {
            for (int i = 0; i < _residentLayers; i++)
            {
                _gpu.Free(_gpuTqKCache![i]);
                _gpu.Free(_gpuTqVCache![i]);
                _gpu.Free(_gpuSignPatterns![i]);
            }
            _gpu.Free(_gpuCodebook!);
            _gpu.Free(_gpuBoundaries!);
            _gpu.Free(_rotatedQ!);
            _gpu.Free(_evictK!);
            _gpu.Free(_evictV!);
        }
        _gpu.Free(_attnScoresScratch);

        // Gemma 4 rope_freqs table (#309), null unless present + sized for the model.
        if (_gpuRopeFreqs is { } ropeFreqs) _gpu.Free(ropeFreqs);

        // Gemma 4 PLE shared buffers (issue #351), null unless _hasPle. The per-layer PLE weight
        // arrays were freed in the layer loop above; these are the model-wide proj/norm + scratch.
        if (_gpuPleRow is { } pleRow) _gpu.Free(pleRow);
        if (_gpuPerLayerModelProj is { } plProj) _gpu.Free(plProj);
        if (_gpuPerLayerProjNorm is { } plProjNorm) _gpu.Free(plProjNorm);
        if (_gpuProjPerLayer is { } projPerLayer) _gpu.Free(projPerLayer);
        if (_gpuPleSlice is { } pleSlice) _gpu.Free(pleSlice);
        if (_gpuPleX is { } pleX) _gpu.Free(pleX);
        if (_gpuPleY is { } pleY) _gpu.Free(pleY);

        // Flash-decoding split-KV (#312) partial buffers (null unless the opt-in gate enabled them)
        if (_splitKvPartialO is { } skO) _gpu.Free(skO);
        if (_splitKvPartialMeta is { } skM) _gpu.Free(skM);

        // SnapKV (#59) buffers
        if (_snapKvQCapture is { } capBuf) _gpu.Free(capBuf);
        if (_snapKvScoreAccum is { } accBuf) _gpu.Free(accBuf);
        if (_snapKvScoreScratch is { } scrBuf && _snapKvScoreScratchOwned) _gpu.Free(scrBuf);

        // Batched-verify scratch (#308 PR1c). Guarded: only fully-allocated when _bvK > 0 (a
        // partial alloc that threw is freed in EnsureBatchVerifyScratch's catch, leaving _bvK==0).
        if (_bvK > 0) FreeBatchVerifyScratch();

        _kvCache.Dispose();
    }

    /// <summary>
    /// FFN scratch dimension: MoE expert FFNs write _expertDim rows; dense FFNs write _intermDim.
    /// Centralized so the MoE-vs-dense distinction can't drift (issue #315).
    /// </summary>
    internal static int ComputeFfnScratchDim(bool isMoE, int intermDim, int expertDim)
        => isMoE ? expertDim : intermDim;

    /// <summary>
    /// Invariant guard for the FFN scratch buffers (issue #315 / "the MoE-on-Vulkan garble
    /// chased since #2"). VulkanBackend.MatMul derives output row count from
    /// output.ElementCount, so an expert MatMul writing into a buffer sized
    /// max(_intermDim,_expertDim) would silently corrupt expert output. Fail loudly instead.
    /// </summary>
    internal static void ValidateFfnScratchDim(bool isMoE, int scratchDim, int intermDim, int expertDim)
    {
        if (isMoE)
        {
            if (expertDim <= 0)
                throw new InvalidOperationException(
                    "MoE model (IsMoE=true) but ExpertIntermediateDim is 0 — check GGUF metadata.");
            if (scratchDim != expertDim)
                throw new InvalidOperationException(
                    $"MoE FFN scratch dim {scratchDim} must equal _expertDim {expertDim}, " +
                    $"not max(_intermDim={intermDim}, _expertDim={expertDim}). Expert MatMuls write " +
                    "_expertDim rows; an oversized buffer corrupts expert output (issue #315).");
        }
        else if (scratchDim != intermDim)
        {
            throw new InvalidOperationException(
                $"Dense FFN scratch dim {scratchDim} must equal _intermDim {intermDim} (issue #315).");
        }
    }

    private static long EstimateGpuTensorBytes(GgufTensorInfo tensor)
    {
        if (tensor.DType == DType.Float32 || IsRawGpuQuant(tensor.DType))
            return (tensor.ByteSize + 3) & ~3L;

        return tensor.ElementCount * sizeof(float);
    }

    /// <summary>
    /// Weight quantizations uploaded to the GPU as raw blocks (dequantized in-shader by the
    /// matching <c>VulkanBackend.MatMul</c> matvec dispatch) rather than expanded to F32 on
    /// the CPU. Keeping these quantized is the whole point of the GPU matvec shaders.
    /// </summary>
    internal static bool IsRawGpuQuant(DType dtype) =>
        dtype is DType.Q4_K or DType.Q5_K or DType.Q6_K or DType.Q8_0 or DType.Q4_0
            or DType.IQ4_XS or DType.IQ3_S or DType.IQ3_XXS or DType.Q3_K or DType.IQ2_S;
}
