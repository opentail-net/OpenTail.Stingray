
namespace OpenTail.Stingray.Engine;

// Part of ForwardPass (see ForwardPass.cs for the type summary). Single-token decode: Forward /
// ForwardEmbedding / RunTrunk (the per-token sequential path), RoPE application, MLA (DeepSeek-V2/
// V3 compressed-latent attention) QKV compute, and norm/router tracing.
public sealed unsafe partial class ForwardPass
{
    /// <summary>
    /// Run one token through the full transformer. Returns logits span.
    /// </summary>
    public ReadOnlySpan<float> Forward(int token, int position) => ForwardWithCache(token, position, _kvCache);

    /// <summary>
    /// One decode step against an explicit KV cache: the primary cache for <see cref="Forward"/>, an external one for
    /// the sequential external-cache prefill. One computation for both (the external-cache path used to run its own
    /// simpler layer loop, which diverged from this one on MoE leading dense blocks and partial rotary).
    /// </summary>
    internal ReadOnlySpan<float> ForwardWithCache(int token, int position, PagedKvCache cache)
    {
        using var writing = SimdKernels.ForWriting();
        _currentPos = position;

        // 1. Embedding lookup (single-row dequant, no full table materialization)
        EmbedToken(token, position);

        // Gemma family scales embeddings by sqrt(EmbeddingDim) before the trunk.
        if (_hp.EmbeddingScale != 1f)
            SimdKernels.ScaleInPlace(_hidden, _hp.EmbeddingScale, _embDim);

        if (_hp.HasPerLayerTokenEmbd)
            BuildPerLayerProjections(token);

        // Muse-Glimmer: unweighted RMSNorm on the embedding before layer 0.
        if (_hp.InputEmbeddingRmsNorm)
            SimdKernels.PureRmsNorm(_hidden, _hidden, _embDim, _hp.RmsNormEps);

        return RunTrunk(position, token, 0, cache);
    }

    /// <summary>
    /// Forward a single position from a PRECOMPUTED embedding (e.g. a vision soft token)
    /// instead of a token-table lookup, returning the next-token logits.
    ///
    /// Differs from <see cref="Forward"/> in two model-faithful ways for multimodal input
    /// (llama.cpp src/models/gemma4.cpp):
    ///   • does NOT apply the Gemma sqrt(EmbeddingDim) embedding scale — raw image/audio
    ///     embeddings arrive already final (gemma4.cpp:182, "do not normalize weights for
    ///     raw embeddings input"); and
    ///   • uses the padding token (id 0) for the per-layer-embedding (PLE) table lookup,
    ///     while still projecting the supplied embedding (gemma4.cpp build_inp_per_layer
    ///     multimodal branch).
    ///
    /// Attention is causal, consistent with the existing sequential Gemma path. (Gemma's
    /// reference toggles bidirectional attention within an image span; replicating that
    /// needs the batched layer-by-layer path, which is gated off for per-layer-head-dim
    /// models — tracked as a follow-up on issue #250.)
    /// </summary>
    /// <inheritdoc/>
    public bool SupportsEmbeddingInput => true;

    public ReadOnlySpan<float> ForwardEmbedding(ReadOnlySpan<float> embedding, int position)
    {
        int nDs = _hp.NumDeepstack;
        if (embedding.Length != _embDim && embedding.Length != _embDim * (1 + nDs))
            throw new ArgumentException(
                $"embedding length {embedding.Length} != model embedding dim {_embDim}" +
                (nDs > 0 ? $" (or {_embDim * (1 + nDs)} with {nDs} deepstack slices)." : "."));

        _currentPos = position;
        embedding[.._embDim].CopyTo(new Span<float>(_hidden, _embDim));
        // Deepstack slices ride along for this token only; RunTrunk adds them before their mapped layers.
        _deepstackSlices = embedding.Length > _embDim ? embedding[_embDim..].ToArray() : null;

        // Note: no Gemma EmbeddingScale here (see remarks); Granite's embedding_scale does apply to raw embeddings.
        if (_hp.ScaleRawEmbeddings && _hp.EmbeddingScale != 1f)
            SimdKernels.ScaleInPlace(_hidden, _hp.EmbeddingScale, _embDim);
        // BLOOM: token_embd_norm on the precomputed embedding as well (text-only BLOOM never reaches this path).
        if (_embNormW is not null)
            SimdKernels.LayerNorm(_hidden, _hidden, _embNormW, _embNormB, _embDim, _hp.RmsNormEps);
        // PLE uses the padding token row.
        if (_hp.HasPerLayerTokenEmbd)
            BuildPerLayerProjections(0);
        // muse-glimmer.cpp norms whatever build_inp_embd produced, raw embeddings included.
        if (_hp.InputEmbeddingRmsNorm)
            SimdKernels.PureRmsNorm(_hidden, _hidden, _embDim, _hp.RmsNormEps);

        try { return RunTrunk(position, traceToken: -1); }
        finally { _deepstackSlices = null; }
    }

    /// <summary>
    /// Feeds <paramref name="count"/> precomputed embedding rows (vision soft tokens, each <see cref="_embDim"/> wide or
    /// with deepstack slices appended) at positions <paramref name="startPos"/>.., like that many
    /// <see cref="ForwardEmbedding"/> calls, and returns the last row's logits. Runs the batched <see cref="PrefillCore"/>
    /// trunk where it applies (register M-RoPE images first, as for ForwardEmbedding); configurations the batched trunk
    /// excludes take the per-row path.
    /// </summary>
    /// <param name="states">Left out, or room for every row's state after the final norm (<see cref="LastHidden"/> of each step). No logits are worked out then.</param>
    public ReadOnlySpan<float> PrefillEmbeddings(ReadOnlySpan<float> rows, int count, int startPos, Span<float> states = default)
    {
        if (count <= 0 || rows.Length % count != 0) throw new ArgumentException("rows must hold count equal-width rows.");
        int width = rows.Length / count;
        int nDs = _hp.NumDeepstack;
        if (width != _embDim && width != _embDim * (1 + nDs))
            throw new ArgumentException($"embedding width {width} != model embedding dim {_embDim}" +
                (nDs > 0 ? $" (or {_embDim * (1 + nDs)} with {nDs} deepstack slices)." : "."));

        if (!states.IsEmpty && states.Length != count * _embDim) throw new ArgumentException($"states must hold {count} x {_embDim} values.", nameof(states));

        bool batched = CanPrefillEmbeddingsWithCache(count);
        if (!batched)
        {
            ReadOnlySpan<float> logits = default;
            for (int i = 0; i < count; i++)
            {
                logits = ForwardEmbedding(rows.Slice(i * width, width), startPos + i);
                if (!states.IsEmpty) LastHidden.CopyTo(states[(i * _embDim)..]);
            }
            return states.IsEmpty ? logits : default;
        }
        fixed (float* p = rows)
            return PrefillCore(new int[count], _kvCache, startPos, outAllHiddenStates: states,
                embeddingRows: p, embeddingWidth: width);
    }

    /// <summary>A token's row of the embedding table, as <see cref="PrefillEmbeddings"/> takes it: to read words and other rows in one go.</summary>
    public void TokenEmbedding(int token, Span<float> row)
    {
        if (row.Length != _embDim) throw new ArgumentException($"row must hold {_embDim} values.", nameof(row));
        fixed (float* to = row) EmbedTokenInto(token, to);
    }

    /// <summary>
    /// True when the batched embedding prefill applies to <paramref name="count"/> rows. <see cref="PrefillEmbeddings"/>
    /// runs one <c>PrefillCore</c> pass only then (otherwise it steps row by row), and
    /// <see cref="PrefillEmbeddingsWithCache"/> refuses when it is false.
    /// </summary>
    internal bool CanPrefillEmbeddingsWithCache(int count) =>
        count > 1 && RecurrentBatchedPrefillApplies && _layerHeadDim is null && !_usesUnweightedNorm && !_perTokenTrunkOnly
        && _tqKvCache == null && !_hp.HasPerLayerTokenEmbd && (!_hp.IsMoE || MoeBatchedPrefillSupported);

    /// <summary>
    /// Batched embedding prefill of <paramref name="count"/> precomputed rows into the caller's <paramref name="cache"/>,
    /// from <paramref name="startPos"/>: the same <c>PrefillCore</c> pass as <see cref="PrefillEmbeddings"/>, with the K/V
    /// rows written to <paramref name="cache"/>. This pass's own cache and length are not changed, so the caller takes
    /// over the external cache. There is no row-by-row fallback into an external cache: an ineligible configuration throws
    /// before anything is written (the CPU half of the GPU image handoff, see
    /// <c>docs/4-performance/2026-12-01-vulkan-image-prefill-design.md</c>).
    /// </summary>
    public ReadOnlySpan<float> PrefillEmbeddingsWithCache(ReadOnlySpan<float> rows, int count, PagedKvCache cache, int startPos)
    {
        if (!CanPrefillEmbeddingsWithCache(count))
            throw new InvalidOperationException(
                $"the batched embedding prefill does not apply to {count} rows on this model; nothing was written.");
        if (rows.Length % count != 0) throw new ArgumentException("rows must hold count equal-width rows.");
        int width = rows.Length / count;
        int nDs = _hp.NumDeepstack;
        if (width != _embDim && width != _embDim * (1 + nDs))
            throw new ArgumentException($"embedding width {width} != model embedding dim {_embDim}" +
                (nDs > 0 ? $" (or {_embDim * (1 + nDs)} with {nDs} deepstack slices)." : "."));
        fixed (float* p = rows)
            return PrefillCore(new int[count], cache, startPos, embeddingRows: p, embeddingWidth: width);
    }

    /// <summary>Deepstack slices 1..N of the current multimodal token (null otherwise); see
    /// <see cref="ModelHyperparams.DeepstackMapping"/>.</summary>
    private float[]? _deepstackSlices;

    /// <summary>
    /// Shared transformer trunk for <see cref="Forward"/> and <see cref="ForwardEmbedding"/>:
    /// assumes <c>_hidden</c> (and, for PLE models, the per-layer projections) are already
    /// populated for <paramref name="position"/>. <paramref name="traceToken"/> is used only
    /// for the optional norm trace (−1 for embedding input).
    /// </summary>
    /// <summary>
    /// Layer-split decode (<see cref="VulkanLayerSplitForwardPass"/>): layers [0, <paramref name="startLayer"/>)
    /// ran elsewhere and produced <paramref name="hidden"/>; this runs [startLayer, NumLayers) plus the
    /// output head. The token is still embedded here because Gemma 4's per-layer inputs are built from
    /// the scaled token embedding, not from the mid-trunk hidden state.
    /// </summary>
    internal ReadOnlySpan<float> ForwardFromHidden(ReadOnlySpan<float> hidden, int token, int position, int startLayer)
    {
        _currentPos = position;
        EmbedToken(token, position);
        if (_hp.EmbeddingScale != 1f)
            SimdKernels.ScaleInPlace(_hidden, _hp.EmbeddingScale, _embDim);
        if (_hp.HasPerLayerTokenEmbd)
            BuildPerLayerProjections(token);
        hidden.CopyTo(new Span<float>(_hidden, _embDim));
        // Layer 0 never appends here, and PagedKvCache allocates a page only on layer 0's append.
        if (startLayer > 0) _kvCache.ReserveBlock();
        return RunTrunk(position, token, startLayer);
    }

    private ReadOnlySpan<float> RunTrunk(int position, int traceToken, int startLayer = 0, PagedKvCache? cache = null)
    {
        PagedKvCache kvc = cache ?? _kvCache;
        float embNorm = _traceNorms ? L2Norm(_hidden, _embDim) : 0f;

        StageCapture.Record("cpu", -1, StageCapture.Stages.Embed,
            new ReadOnlySpan<float>(_hidden, _embDim));

        bool profDecode = DecodeProfileTimers.Enabled;
        if (profDecode) DecodeProfileTimers.CountToken();

        // Models with non-attention layers (Mamba-2, short conv, MLP-only) may have no attention at layer 0, whose
        // append normally allocates the block: reserve it up front (idempotent within a block, no pages allocated).
        if (HasNonAttentionLayers && _tqKvCache is null) kvc.ReserveBlock();

        // 2. Transformer layers
        for (int layer = startLayer; layer < _hp.NumLayers; layer++)
        {
            long layerStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            long namedTicks = 0;
            long stageStart;

            int layerHd = _layerHeadDim?[layer] ?? _headDim;
            // Per-layer KV head count (Gemma 4 12B: 8 GQA on SWA, 1 MQA on the global
            // k_eq_v layers). Falls back to the model-level count for every other arch.
            int layerKv = _hp.LayerKvHeads is { } lkv ? lkv[layer] : _numKvHeads;
            // Per-layer query head count (Laguna-XS: 48 full / 64 SWA); the model-level count otherwise.
            int layerHeads = _layerNumHeads is { } lnh ? lnh[layer] : _numHeads;
            // Per-layer feed-forward width (OpenELM); the model-level maximum otherwise. The FFN below reads _intermDim.
            if (_layerIntermDim is { } lfd) _intermDim = lfd[layer];
            int qDimL = layerHeads * layerHd;
            int kvDimL = layerKv * layerHd;
            int kvSrc = _layerKvSrc is not null ? _layerKvSrc[layer] : -1;
            bool kvShared = kvSrc >= 0;
            int effLayer = kvShared ? kvSrc : layer;
            bool isSwa = _isSwaLayer is not null && _isSwaLayer[layer];
            int windowSize = isSwa ? _hp.SlidingWindowSize : _hp.ChunkWindowCode(layer);
            // Gemma 4 12B global layers carry no attn_v (attention_k_eq_v): V reuses the
            // raw K projection (pre QK-norm, pre-RoPE). These layers always own their KV.
            bool kEqV = _hp.AttentionKEqV && !isSwa && _wv[layer].DataPtr is null;

            // Granite 4.0 Vision deepstack: add this layer's projector slice (llama.cpp granite.cpp).
            if (_deepstackSlices is not null && layer > 0 && _hp.DeepstackMapping![layer] is int dsIdx && dsIdx >= 1)
                fixed (float* ds = &_deepstackSlices[(dsIdx - 1) * _embDim])
                    SimdKernels.AddInPlace(_hidden, ds, _embDim);

            // Save residual
            Copy(_residual, _hidden, _embDim);
            // SmallThinker's MoE router reads the layer input, before the attention norm (smallthinker.cpp): keep a copy for MoeFfn.
            if (_layerInputMoe is not null) Copy(_layerInputMoe, _hidden, _embDim);

            // Pre-attention norm (LayerNorm w/ bias for gptneox, RMSNorm otherwise). OLMo2 has no
            // attn_norm tensor at all — attention reads the raw residual, normed only by a POST-
            // attention norm applied to the sublayer's output (below, before the residual add).
            stageStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            if (_usesUnweightedNorm)
            {
                SimdKernels.PureLayerNorm(_normBuf, _hidden, _embDim, _hp.RmsNormEps);
            }
            else if (_attnNorm[layer].DataPtr is null)
            {
                Copy(_normBuf, _hidden, _embDim);
            }
            else
            {
                var normW = GetNormWeight(_attnNorm[layer]);
                var attnNormB = _hasNormBias && _bAttnNorm is not null ? _bAttnNorm[layer] : null;
                FastNorm(_normBuf, _hidden, normW, attnNormB, _embDim, _hp.RmsNormEps);
            }
            StageCapture.Record("cpu", layer, StageCapture.Stages.AttnNorm,
                new ReadOnlySpan<float>(_normBuf, _embDim));
            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.RmsNorm, d);
                namedTicks += d;
                stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            }

            // Falcon-H1 (parallel): the Mamba-2 mixer reads this same normed input as attention. Its output is held
            // and added to the attention output after the o-projection (see the join before AfterAttentionBlock).
            bool ssmParallel = _m2Parallel && HasMamba2Mixer(layer);
            if (ssmParallel) Mamba2Step(layer, _normBuf, _m2ParOut);

            // Mamba-2 mixer layer (granitehybrid): replaces the whole attention block, then joins the shared
            // residual scale / residual add / FFN path below.
            if (_m2 is not null && IsMamba2Layer(layer))
            {
                long mixStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                Mamba2Step(layer, _normBuf, _hidden);
                if (profDecode)
                {
                    long d = System.Diagnostics.Stopwatch.GetTimestamp() - mixStart;
                    DecodeProfileTimers.Add(DecodeProfileTimers.Category.Mixer, d);
                    namedTicks += d;
                }
                AppendZeroKv(layer);
                goto AfterAttentionBlock;
            }

            // Kimi Delta Attention layer (bailingmoe3): the KDA mixer replaces attention (its KV row stays zero).
            if (IsKdaLayer(layer))
            {
                long mixStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                KdaMix(layer, _normBuf, _hidden, 1);
                if (profDecode)
                {
                    long d = System.Diagnostics.Stopwatch.GetTimestamp() - mixStart;
                    DecodeProfileTimers.Add(DecodeProfileTimers.Category.Mixer, d);
                    namedTicks += d;
                }
                AppendZeroKv(layer);
                goto AfterAttentionBlock;
            }

            // Mamba-1 layer (Jamba): the Mamba-1 mixer replaces attention (its KV row stays zero).
            if (IsMamba1Layer(layer))
            {
                Mamba1Step(layer, _normBuf, _hidden);
                AppendZeroKv(layer);
                goto AfterAttentionBlock;
            }

            // LFM2 gated short-conv layer: replaces attention, then the shared residual + FFN path.
            if (_scIn is not null && IsShortConvLayer(layer))
            {
                ShortConvStep(layer, _normBuf, _hidden);
                AppendZeroKv(layer);
                goto AfterAttentionBlock;
            }

            // Nemotron-H MLP-only layer: FFN on the attn_norm output, own residual, no attention.
            if (_hp.HybridFfnOnlyLayer is { } ffnOnly && ffnOnly[layer])
            {
                AppendZeroKv(layer);
                long ffnOnlyStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                // Nemotron-3.5: the FFN-only blocks are MoE layers (ffn_gate_inp present); Nemotron-H dense blocks stay dense.
                FfnBlock(layer);
                if (profDecode)
                {
                    long d = System.Diagnostics.Stopwatch.GetTimestamp() - ffnOnlyStart;
                    DecodeProfileTimers.Add(DecodeProfileTimers.Category.Ffn, d);
                    namedTicks += d;
                }
                SimdKernels.AddInPlace(_hidden, _residual, _embDim);
                goto AfterFfnBlock;
            }

            // Q projection always runs on the active layer's weights.
            // For per-layer head_dim or per-layer KV-head models the trailing bytes of _q/_k/_v are stale
            // from a wider prior layer; zero them so subsequent Attention reads (which
            // stride by the active layerHd) don't pick up garbage on heads beyond
            // numHeads*layerHd, and KV cache pages don't carry inter-layer pollution.
            if (_layerHeadDim is not null || _hp.LayerKvHeads is not null)
            {
                int qBytes = _numHeads * _maxHeadDim;
                int kvBytes = _numKvHeads * _maxHeadDim;
                new Span<float>(_q, qBytes).Clear();
                new Span<float>(_k, kvBytes).Clear();
                new Span<float>(_v, kvBytes).Clear();
            }
            if (_isMla)
            {
                // MLA (DeepSeek-V2/V3): compressed-latent K/V, not a direct wk/wv projection --
                // see MlaComputeQkv's doc comment for the internal layout this writes.
                MlaComputeQkv(layer, _normBuf, _q, _k, _v);
            }
            else
            {
                FusedMatVec(_q, _wq[layer], _normBuf, qDimL, _embDim);
                if (!kvShared)
                {
                    if (kEqV)
                    {
                        // Gemma 4 12B global layers: no attn_v weight — V is the raw K
                        // projection (copied BEFORE QK-norm and RoPE, then plain-RMS-normed
                        // below). Mirrors CudaForwardPass CopyDevice(vView, kView).
                        FusedMatVec(_k, _wk[layer], _normBuf, kvDimL, _embDim);
                        Copy(_v, _k, kvDimL);
                    }
                    else if (_layerHeadDim is not null)
                    {
                        // Gemma 4: K and V share row count and dtype — fuse via
                        // MatVecDual so the row loops interleave and the input
                        // vector reads amortize. The row-interleave changes the FP
                        // ordering vs sequential matvecs by ~ULP; gated to the
                        // per-layer head_dim path because cumulative trunk drift
                        // breaks Qwen3.6-27B-MTP byte parity (see
                        // feedback_qkv_matvecdual_breaks_mtp_parity).
                        SimdKernels.MatVecDual(_k, _wk[layer].DataPtr, _v, _wv[layer].DataPtr,
                            _normBuf, kvDimL, _embDim, _wk[layer].DType, _wv[layer].DType);
                    }
                    else
                    {
                        FusedMatVec(_k, _wk[layer], _normBuf, kvDimL, _embDim);
                        FusedMatVec(_v, _wv[layer], _normBuf, kvDimL, _embDim);
                    }
                }
            }
            // Muse-Glimmer / afmoe: gate = attn_gate · attn_norm_out, applied after attention (below).
            // Spark-X: one gate row per head (see the apply site). Also for MLA layers (bailingmoe3: one sigmoid per head).
            if (_attnGate is not null)
                FusedMatVec(_attnGateBuf, _attnGate[layer], _normBuf, _attnGatePerHead ? layerHeads : qDimL, _embDim);
            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.QkvProj, d);
                namedTicks += d;
                stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            }

            StageCapture.Record("cpu", layer, StageCapture.Stages.VProj,
                new ReadOnlySpan<float>(_v, kvDimL));

            if (_hasAttnBias)
            {
                SimdKernels.AddInPlace(_q, _bq[layer], qDimL);
                if (!kvShared)
                {
                    SimdKernels.AddInPlace(_k, _bk[layer], kvDimL);
                    SimdKernels.AddInPlace(_v, _bv[layer], kvDimL);
                }
            }

            // NoPE: skip RoPE for NoPE layers. Command-R (cohere2) has the opposite rule from
            // Llama-4/SmolLM3's period-based skip: RoPE runs ONLY on SWA layers, never on
            // global ones (see ModelHyperparams.RopeOnlySwaLayers) — ANDed in on top of the
            // period-based check, which cohere2 never sets anyway.
            bool useRoPE = _hp.NoRopeLayerStep == 0
                || (layer + 1) % _hp.NoRopeLayerStep != 0;
            if (_hp.RopeOnlySwaLayers) useRoPE = useRoPE && isSwa;

            // Qwen3 (weighted QK-norm): apply norm BEFORE RoPE (per reference implementation)
            // Llama-4 (L2 QK-norm): apply norm AFTER RoPE (per llama.cpp)
            if (_hasQkNorm && !_hp.UseL2QkNorm && !_hp.QkNormAfterRope)
            {
                ApplyQkNormLayer(_q, kvShared ? null : _k, layer, layerHd, layerKv, layerHeads);
            }

            // Gemma 4: V is plain per-head RmsNorm (no learned weight) before cache.
            // Matches llama.cpp src/models/gemma4.cpp line 227:
            //   Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps)
            if (_layerHeadDim is not null && !kvShared)
            {
                PerHeadPureRmsNorm(_v, layerKv, layerHd, _hp.RmsNormEps);
            }

            StageCapture.Record("cpu", layer, StageCapture.Stages.VNorm,
                new ReadOnlySpan<float>(_v, kvDimL));

            if (useRoPE)
            {
                ApplyRopeLayer(_q, position, layerHeads, layer, layerHd);
                if (!kvShared)
                    ApplyRopeLayer(_k, position, layerKv, layer, layerHd);
            }
            else if (_hp.AttnTempScale != 0f)
            {
                // Llama 4 attention temperature tuning on the NoPE layers (llama.cpp llm_graph_input_attn_temp).
                SimdKernels.ScaleInPlace(_q, _hp.AttnTempFactor(position), layerHeads * layerHd);
            }

            // Hunyuan-Dense (weighted QK-norm): apply norm AFTER RoPE, on the already-rotated Q/K
            if (_hasQkNorm && !_hp.UseL2QkNorm && _hp.QkNormAfterRope)
            {
                ApplyQkNormLayer(_q, kvShared ? null : _k, layer, layerHd, layerKv, layerHeads);
            }

            // L2 QK-norm (Llama-4): only on RoPE layers, applied after RoPE
            if (_hasQkNorm && _hp.UseL2QkNorm && useRoPE)
            {
                PerHeadPureRmsNorm(_q, layerHeads, layerHd, _hp.RmsNormEps);
                if (!kvShared)
                    PerHeadPureRmsNorm(_k, _numKvHeads, layerHd, _hp.RmsNormEps);
            }

            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.RoPE, d);
                namedTicks += d;
                stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            }

            // Store K, V in cache. KV-share layers don't append — the source layer's
            // cache slot is shared via effLayer in the Attention call below.
            // PagedKvCache.Append requires exactly cache.KvDim floats; for per-layer
            // head_dim or per-layer KV-head models the trailing (KvDim - kvDimL) floats were just zeroed.
            if (!kvShared)
            {
                int appendLen = _layerHeadDim is not null || _hp.LayerKvHeads is not null ? kvc.KvDim : kvDimL;
                if (_tqKvCache != null)
                {
                    _tqKvCache.Append(layer,
                        new ReadOnlySpan<float>(_k, appendLen),
                        new ReadOnlySpan<float>(_v, appendLen));
                }
                else
                {
                    kvc.Append(layer,
                        new ReadOnlySpan<float>(_k, appendLen),
                        new ReadOnlySpan<float>(_v, appendLen));
                }
            }

            // Attention
            if (profDecode) stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            if (_tqKvCache != null)
                TqAttention(layer, position);
            else
                Attention(kvc, effLayer, layer, position, layerHd, windowSize, layerKv, layerHeads);
            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.Attention, d);
                namedTicks += d;
                stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            }

            // Output projection (input width is per-layer qDim).
            StageCapture.Record("cpu", layer, StageCapture.Stages.AttnOut,
                new ReadOnlySpan<float>(_attnOut, qDimL));

            // Attention output gate: attn *= sigmoid(gate) before Wo.
            if (_attnGate is not null) ApplyAttentionGate(_attnOut, _attnGateBuf, layerHeads, qDimL);

            if (_isMla)
            {
                // _attnOut is zero-padded to _maxHeadDim per head (see MlaComputeQkv); _wo's
                // real GGUF shape expects numHeads*_mlaVDim, not numHeads*_maxHeadDim.
                MlaCompactAttnOut(_attnOut, _mlaAttnOutCompact);
                FusedMatVec(_hidden, _wo[layer], _mlaAttnOutCompact, _embDim, _numHeads * _mlaVDim);
            }
            else
            {
                if (SimdKernels.Q5KDecodeQ8KActivations && _wo[layer].DType == DType.Q5_K)
                    SimdKernels.MatVecQ5K_Q8K(_hidden, _wo[layer].DataPtr, _attnOut, _embDim, qDimL);
                else
                    FusedMatVec(_hidden, _wo[layer], _attnOut, _embDim, qDimL);
            }
            if (_hasAttnOutputBias)
                SimdKernels.AddInPlace(_hidden, _bo[layer], _embDim);
            StageCapture.Record("cpu", layer, StageCapture.Stages.OProj,
                new ReadOnlySpan<float>(_hidden, _embDim));
            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.OutProj, d);
                namedTicks += d;
            }

            // Falcon-H1 join: attn_out + ssm_out, both before the residual (llama.cpp falcon-h1.cpp: layer_out = attn_out + ssm_out).
            if (ssmParallel) SimdKernels.AddInPlace(_hidden, _m2ParOut, _embDim);

            AfterAttentionBlock:
            // Gemma 4: post-attention RmsNorm BEFORE the residual add.
            if (_postAttnNorm is not null)
            {
                var paNormW = GetNormWeight(_postAttnNorm[layer]);
                FastRmsNorm(_hidden, _hidden, paNormW, _embDim, _postNormEps);
            }

            // Granite/MiniCPM: scale the sublayer output before it joins the residual stream.
            if (_hp.ResidualScale != 1f)
                SimdKernels.ScaleInPlace(_hidden, _hp.ResidualScale, _embDim);

            if (_hp.UseParallelResidual)
            {
                // GPT-NeoX: x = inpL + attn(ln1(inpL)) + ffn(ln2(inpL)). _hidden currently
                // holds attn_out (pre-residual, bias/scale already applied above); _residual
                // still holds inpL untouched (saved before the attn-norm, never overwritten
                // since — unlike the sequential branch below, nothing here copies into it
                // until the very end). Stash attn_out before DenseFfn/MoeFfn overwrite
                // _hidden, and compute the FFN norm from the SAME inpL, not from attn_out+inpL.
                Copy(_parAttnOut, _hidden, _embDim);
                if (_traceNorms) _normTraceAttn![layer] = L2Norm(_parAttnOut, _embDim);

                var ffnNormWp = GetNormWeight(_ffnNorm[layer]);
                stageStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                var ffnNormBp = _hasNormBias && _bFfnNorm is not null ? _bFfnNorm[layer] : null;
                FastNorm(_normBuf, _residual, ffnNormWp, ffnNormBp, _embDim, _hp.RmsNormEps);
                if (profDecode)
                {
                    long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                    DecodeProfileTimers.Add(DecodeProfileTimers.Category.RmsNorm, d);
                    namedTicks += d;
                    stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
                }

                FfnBlock(layer);
                if (profDecode)
                {
                    long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                    DecodeProfileTimers.Add(DecodeProfileTimers.Category.Ffn, d);
                    namedTicks += d;
                }

                // 3-way residual sum: _hidden(ffn_out) + _parAttnOut(attn_out) + _residual(inpL).
                SimdKernels.AddInPlace(_hidden, _parAttnOut, _embDim);
                SimdKernels.AddInPlace(_hidden, _residual, _embDim);
                Copy(_residual, _hidden, _embDim);
            }
            else
            {
            // Residual
            SimdKernels.AddInPlace(_hidden, _residual, _embDim);

            if (_traceNorms) _normTraceAttn![layer] = L2Norm(_hidden, _embDim);

            StageCapture.Record("cpu", layer, StageCapture.Stages.PostAttnResidual,
                new ReadOnlySpan<float>(_hidden, _embDim));

            // Nemotron-H attention / Mamba-2 layers carry no FFN.
            if (_hp.HybridNoFfnLayer is { } noFfn && noFfn[layer]) goto AfterFfnBlock;

            // Save residual for FFN
            Copy(_residual, _hidden, _embDim);

            // Pre-FFN norm (LayerNorm w/ bias for starcoder2/gptneox-style archs, RMSNorm
            // otherwise). OLMo2 has no ffn_norm tensor at all — FFN reads the raw post-attention
            // residual directly, normed only by a POST-FFN norm applied to the sublayer's output
            // below, before the residual add.
            stageStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            if (_usesUnweightedNorm)
            {
                SimdKernels.PureLayerNorm(_normBuf, _hidden, _embDim, _hp.RmsNormEps);
            }
            else if (_ffnNorm[layer].DataPtr is null)
                Copy(_normBuf, _hidden, _embDim);
            else
            {
                var ffnNormW = GetNormWeight(_ffnNorm[layer]);
                var ffnNormBSeq = _hasNormBias && _bFfnNorm is not null ? _bFfnNorm[layer] : null;
                FastNorm(_normBuf, _hidden, ffnNormW, ffnNormBSeq, _embDim, _hp.RmsNormEps);
            }
            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.RmsNorm, d);
                namedTicks += d;
                stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            }

            FfnBlock(layer);
            if (profDecode)
            {
                long d = System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.Ffn, d);
                namedTicks += d;
            }

            // Gemma 4: post-FFN RmsNorm before the residual add.
            if (_postFfwNorm is not null)
            {
                var pfNormW = GetNormWeight(_postFfwNorm[layer]);
                FastRmsNorm(_hidden, _hidden, pfNormW, _embDim, _postNormEps);
            }

            // Granite/MiniCPM: scale the sublayer output before it joins the residual stream.
            if (_hp.ResidualScale != 1f)
                SimdKernels.ScaleInPlace(_hidden, _hp.ResidualScale, _embDim);

            // Residual (post-attn output that includes its own residual).
            SimdKernels.AddInPlace(_hidden, _residual, _embDim);
            }

            AfterFfnBlock:
            StageCapture.Record("cpu", layer, StageCapture.Stages.PostFfnResidual,
                new ReadOnlySpan<float>(_hidden, _embDim));

            if (_hp.HasPerLayerTokenEmbd)
                ApplyPerLayerEmbedding(layer);

            StageCapture.Record("cpu", layer, StageCapture.Stages.PostPle,
                new ReadOnlySpan<float>(_hidden, _embDim));

            // Gemma 4: per-layer learned output scale applies AFTER the PLE injection
            // (matches llama.cpp gemma4 build order — applying it before PLE breaks the
            // residual balance and produces unbounded hidden L2 growth).
            if (_layerOutputScale is not null)
                SimdKernels.ScaleInPlace(_hidden, _layerOutputScale[layer], _embDim);

            // Hidden-state tap: _hidden now holds this layer's output (= next layer's input).
            if (_taps is { } taps && taps.SlotOf(layer) is int tapSlot && tapSlot >= 0)
                CaptureTap(position, tapSlot, _hidden);

            StageCapture.Record("cpu", layer, StageCapture.Stages.LayerOutput,
                new ReadOnlySpan<float>(_hidden, _embDim));

            if (_traceNorms) _normTraceFfn![layer] = L2Norm(_hidden, _embDim);

            if (profDecode)
            {
                long layerTotal = System.Diagnostics.Stopwatch.GetTimestamp() - layerStart;
                DecodeProfileTimers.Add(DecodeProfileTimers.Category.Other, Math.Max(0, layerTotal - namedTicks));
            }
        }

        // Increment KV cache position
        if (_tqKvCache != null)
            _tqKvCache.IncrementPosition();
        else
            kvc.IncrementPosition();

        float preFinalNorm = _traceNorms ? L2Norm(_hidden, _embDim) : 0f;

        // 3. Final norm
        long finalNormStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (_usesUnweightedNorm)
        {
            SimdKernels.PureLayerNorm(_hidden, _hidden, _embDim, _hp.RmsNormEps);
        }
        else
        {
            var outNormW = GetNormWeight(_outputNorm);
            FastNorm(_hidden, _hidden, outNormW, _hasNormBias ? _bOutputNorm : null, _embDim, _hp.RmsNormEps);
        }
        if (profDecode) DecodeProfileTimers.Add(DecodeProfileTimers.Category.RmsNorm, System.Diagnostics.Stopwatch.GetTimestamp() - finalNormStart);

        float postFinalNorm = _traceNorms ? L2Norm(_hidden, _embDim) : 0f;

        // 4. Output projection → logits (fused, no 400MB intermediate buffer)
        if (!SkipOutputProjection)
        {
            long logitsStart = profDecode ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            ProjectLogits(_hidden);
            if (profDecode) DecodeProfileTimers.Add(DecodeProfileTimers.Category.OutProj, System.Diagnostics.Stopwatch.GetTimestamp() - logitsStart);

            // Granite/MiniCPM final-logit scale (already carries llama.cpp's 1/f_logit_scale
            // reciprocal — see ModelHyperparams.LogitScale).
            if (_hp.LogitScale != 1f)
                SimdKernels.ScaleInPlace(_logits, _hp.LogitScale, _hp.VocabSize);

            // Gemma 4 final-logit softcap: x = tanh(x/cap) * cap.
            if (_hp.FinalLogitSoftcap > 0f)
                SimdKernels.SoftcapInPlace(_logits, _hp.VocabSize, _hp.FinalLogitSoftcap);
        }

        if (_traceNorms)
            EmitNormTrace(traceToken, position, embNorm, preFinalNorm, postFinalNorm);

        return SkipOutputProjection ? ReadOnlySpan<float>.Empty : new ReadOnlySpan<float>(_logits, _hp.VocabSize);
    }

    // -- M-RoPE image positions (qwen2vl / qwen3vl / paddleocr text decoders); see MRopeImageLayout --
    private readonly MRopeImageLayout _mropeImages = new();

    /// <summary>True when this model uses M-RoPE sections, so image tokens should be registered with
    /// <see cref="AddMRopeImage"/> before they are fed.</summary>
    public bool UsesMRope => _hp.RopeSections is { Count: > 0 };

    /// <summary>Registers an image whose <paramref name="nx"/> x <paramref name="ny"/> soft tokens occupy KV
    /// slots starting at <paramref name="startSlot"/>. Call before feeding them.</summary>
    public void AddMRopeImage(int startSlot, int nx, int ny)
    {
        if (!UsesMRope || nx <= 0 || ny <= 0) return;
        _mropeImages.Add(startSlot, nx, ny);
    }

    /// <summary>Fills <paramref name="cos"/>/<paramref name="sin"/> (<paramref name="half"/> pairs) for an
    /// M-RoPE slot: pair i uses its section's position on the unbroken frequency ladder
    /// theta^(-2i/ropeDim) (ggml rope_multi, MROPE: sections do not reset the ladder).</summary>
    private void FillMRopeCosSin(int slot, float* cos, float* sin, int half)
    {
        Span<float> pairPos = stackalloc float[half];
        _mropeImages.FillPairPositions(_hp, slot, pairPos);
        for (int i = 0; i < half; i++)
        {
            float a = pairPos[i] * MathF.Pow(_hp.RopeTheta, -2f * i / (2 * half));
            cos[i] = MathF.Cos(a);
            sin[i] = MathF.Sin(a);
        }
    }

    /// <summary>In-place softplus, log(1 + exp(x)), with the usual overflow cut-off (Laguna's attention output gate).</summary>
    /// <summary>Multiplies one position's attention output by its gate; <paramref name="gate"/> holds the projection and is overwritten.</summary>
    private void ApplyAttentionGate(float* attnOut, float* gate, int heads, int qDim)
    {
        if (!_attnGatePerHead)
        {
            // Muse-Glimmer / afmoe: one sigmoid per element (muse-glimmer.cpp).
            SimdKernels.SigmoidInPlace(gate, qDim);
            for (int j = 0; j < qDim; j++) attnOut[j] *= gate[j];
            return;
        }
        // Spark-X (spark2-5.cpp) / Laguna XS: one gate value per head, applied to all headDim values of that head.
        // Activation: sigmoid (Spark-X) or softplus (Laguna, laguna.cpp).
        int headDim = qDim / heads;
        if (_attnGateSoftplus) SoftplusInPlace(gate, heads);
        else SimdKernels.SigmoidInPlace(gate, heads);
        for (int h = 0; h < heads; h++)
            for (int j = 0; j < headDim; j++) attnOut[h * headDim + j] *= gate[h];
    }

    private static void SoftplusInPlace(float* x, int n)
    {
        for (int i = 0; i < n; i++)
            x[i] = x[i] > 20f ? x[i] : MathF.Log(1f + MathF.Exp(x[i]));
    }

    private void ApplyRope(float* x, int pos, int heads)
    {
        if (_mropeImages.Count > 0)
        {
            float* mc = stackalloc float[_ropeHalfDim];
            float* ms = stackalloc float[_ropeHalfDim];
            FillMRopeCosSin(pos, mc, ms, _ropeHalfDim);
            SimdKernels.ApplyRoPECachedNeox(x, mc, ms, heads, _headDim);
            return;
        }
        var cos = _ropeCosTable + (long)pos * _ropeHalfDim;
        var sin = _ropeSinTable + (long)pos * _ropeHalfDim;
        if (_hp.IsNeoxRope)
            SimdKernels.ApplyRoPECachedNeox(x, cos, sin, heads, _headDim);
        else
            SimdKernels.ApplyRoPECached(x, cos, sin, heads, _headDim);
    }

    /// <summary>
    /// Per-layer-aware RoPE: selects the global or SWA cos/sin table for Gemma 4 and
    /// rotates each head's leading <paramref name="layerHd"/> dims.
    /// </summary>
    private void ApplyRopeLayer(float* x, int pos, int heads, int layer, int layerHd)
    {
        bool useSwa = _ropeCosTableSwa != null && _isSwaLayer is not null && _isSwaLayer[layer];
        int halfDim = useSwa ? _ropeHalfDimSwa : _ropeHalfDim;
        float* cosTab = useSwa ? _ropeCosTableSwa : _ropeCosTable;
        float* sinTab = useSwa ? _ropeSinTable    : _ropeSinTable;
        if (useSwa) sinTab = _ropeSinTableSwa;
        var cos = cosTab + (long)pos * halfDim;
        var sin = sinTab + (long)pos * halfDim;
        if (_mropeImages.Count > 0 && !useSwa)
        {
            float* mc = stackalloc float[halfDim];
            float* ms = stackalloc float[halfDim];
            FillMRopeCosSin(pos, mc, ms, halfDim);
            cos = mc;
            sin = ms;
        }
        // Rotated width of this layer. Spark-X (n_rot(il)) rotates a per-layer width; every other family uses the
        // global RopeDim (_ropeDim), so their numerics are unchanged.
        int ropeDimL = _ropeWidthPerLayer ? _layerRopeDim![layer] : _ropeDim;
        if (_hp.IsNeoxRope)
        {
            // Partial RoPE (GPT-NeoX/Pythia: rope.dimension_count < headDim, e.g. 16 of 64):
            // rotate only the leading ropeDimL channels, dims [ropeDimL, layerHd) pass
            // through. ropeDimL == layerHd for every other architecture, so this is a no-op
            // fast path everywhere except gptneox.
            if (ropeDimL < layerHd)
                SimdKernels.ApplyRoPECachedNeoxPartial(x, cos, sin, heads, layerHd, ropeDimL);
            else
                SimdKernels.ApplyRoPECachedNeox(x, cos, sin, heads, layerHd);
        }
        else
        {
            // Partial RoPE, "normal"/interleaved convention (GLM4 non-multimodal:
            // rope.dimension_count=64, headDim=128) — same ropeDimL mechanism as the NEOX
            // branch above, just the interleaved-pair kernel instead of the halfDim-offset one.
            if (ropeDimL < layerHd)
                SimdKernels.ApplyRoPECachedPartial(x, cos, sin, heads, layerHd, ropeDimL);
            else
                SimdKernels.ApplyRoPECached(x, cos, sin, heads, layerHd);
        }
    }

    /// <summary>
    /// MLA (DeepSeek-V2/V3/R1) Q/K/V for one token, replacing the standard wq/wk/wv projections
    /// for this architecture. Writes <paramref name="q"/>/<paramref name="k"/>/<paramref name="v"/>
    /// (each <c>_numHeads * _maxHeadDim</c>-wide, same buffers/stride the standard path uses) with
    /// this class's internal per-head layout: K is <c>[rope(_ropeDim), nope(_mlaNopeDim)]</c> --
    /// ROPE FIRST, unlike ggml's <c>[nope, rope]</c> -- so the existing partial-RoPE path
    /// (<see cref="ApplyRopeLayer"/>, which rotates only the LEADING <c>_ropeDim</c> channels) can
    /// rotate it with no new RoPE code; attention's dot product doesn't care which permutation Q
    /// and K agree on, only that they DO agree, which this and Q's own reordering below guarantee.
    /// V is <c>[v(_mlaVDim), zero-pad(_maxHeadDim - _mlaVDim)]</c> -- padded because
    /// <see cref="PagedKvCache"/>/<see cref="Attention(PagedKvCache,int,int)"/> assume one shared
    /// width for K and V per head, which MLA's independent 192/128 GGUF dims don't naturally have;
    /// the padding contributes exactly zero to the attention-weighted sum by construction, and
    /// callers must read only the first <c>_mlaVDim</c> floats of each head's attention OUTPUT
    /// before the wo projection (see PrefillCoreAttention/RunTrunk's MLA branches).
    ///
    /// <para>Q is a plain per-head projection (<c>_wq[layer]</c>, ggml <c>[nope, rope]</c> order)
    /// since only q_lora_rank==0 "lite" checkpoints are handled -- reordered into this class's
    /// <c>[rope, nope]</c> convention below. Only the legacy unsplit <c>wkv_b</c> tensor layout is
    /// handled for K/V (DeepSeek-V2-Lite ships this); the split <c>wk_b</c>/<c>wv_b</c>
    /// "absorption" layout some newer checkpoints use is not implemented -- such a GGUF has no
    /// <c>attn_kv_b</c> tensor at all, so <see cref="ResolveTensor"/> already fails closed
    /// ("Missing tensor") at load time rather than silently mis-attending.</para>
    /// </summary>
    private void MlaComputeQkv(int layer, float* normBuf, float* q, float* k, float* v)
    {
        int qDimMla = _numHeads * _headDim;

        // Q: standard per-head projection, ggml [nope, rope] order -> reorder to [rope, nope].
        // Projected into _mlaQRaw, NOT _q: callers pass q == _q, and reordering in place overwrote
        // each head's nope channels before copying them.
        if (_wQa is not null)
        {
            FusedMatVec(_qLoraBuf, _wQa[layer], normBuf, _qLoraRank, _embDim);
            FastNorm(_qLoraBuf, _qLoraBuf, GetNormWeight(_qANorm![layer]), null, _qLoraRank, _hp.RmsNormEps);
            FusedMatVec(_mlaQRaw, _wQb![layer], _qLoraBuf, qDimMla, _qLoraRank);
        }
        else
            FusedMatVec(_mlaQRaw, _wq[layer], normBuf, qDimMla, _embDim);
        for (int h = 0; h < _numHeads; h++)
        {
            float* src = _mlaQRaw + (long)h * _headDim; // [nope(_mlaNopeDim), rope(_ropeDim)]
            float* dst = q + (long)h * _maxHeadDim;     // [rope(_ropeDim), nope(_mlaNopeDim)]
            Copy(dst, src + _mlaNopeDim, _ropeDim);
            Copy(dst + _ropeDim, src, _mlaNopeDim);
        }

        // K/V: compress -> norm -> decompress (see the doc comment above for the full shape story).
        FusedMatVec(_mlaKvCmprPe, _wKvAMqa![layer], normBuf, _mlaKvLoraRank + _ropeDim, _embDim);

        var kvANormW = GetNormWeight(_kvANorm![layer]);
        FastNorm(_mlaKvCmprPe, _mlaKvCmprPe, kvANormW, null, _mlaKvLoraRank, _hp.RmsNormEps);

        FusedMatVec(_mlaDecompressed, _wKvB![layer], _mlaKvCmprPe,
            _numHeads * (_mlaNopeDim + _mlaVDim), _mlaKvLoraRank);

        float* kPe = _mlaKvCmprPe + _mlaKvLoraRank; // MQA: identical across every head
        int decompStride = _mlaNopeDim + _mlaVDim;
        for (int h = 0; h < _numHeads; h++)
        {
            float* kHead = k + (long)h * _maxHeadDim;
            float* vHead = v + (long)h * _maxHeadDim;
            float* decompHead = _mlaDecompressed + (long)h * decompStride;

            Copy(kHead, kPe, _ropeDim);
            Copy(kHead + _ropeDim, decompHead, _mlaNopeDim);

            Copy(vHead, decompHead + _mlaNopeDim, _mlaVDim);
            if (_mlaVDim < _maxHeadDim)
                new Span<float>(vHead + _mlaVDim, _maxHeadDim - _mlaVDim).Clear();
        }
    }

    /// <summary>
    /// Rebuilds the legacy fused <c>attn_kv_b</c> ([numHeads*(nope+v)] rows x kvLoraRank cols, F32)
    /// from the split absorption tensors: <c>attn_k_b</c> {nope, kvLora, heads} is W_kb^T per head
    /// (llama.cpp multiplies it into q_nope), so head h's K rows are its transpose;
    /// <c>attn_v_b</c> {kvLora, v, heads} is head h's V rows as stored.
    /// </summary>
    private TensorRef BuildKvBFromSplit(int layer)
    {
        var kb = _model.FindTensor($"blk.{layer}.attn_k_b.weight")
            ?? throw new InvalidOperationException($"Missing tensor: blk.{layer}.attn_k_b.weight (nor attn_kv_b)");
        var vb = _model.FindTensor($"blk.{layer}.attn_v_b.weight")
            ?? throw new InvalidOperationException($"Missing tensor: blk.{layer}.attn_v_b.weight");
        int nope = _mlaNopeDim, v = _mlaVDim, r = _mlaKvLoraRank, h = _numHeads;
        var kbF = new float[(long)nope * r * h];
        var vbF = new float[(long)r * v * h];
        Dequantize.ToFloat32(_model.GetTensorData(kb), kbF, kb.DType, kbF.Length);
        Dequantize.ToFloat32(_model.GetTensorData(vb), vbF, vb.DType, vbF.Length);
        int rowsPerHead = nope + v;
        long total = (long)h * rowsPerHead * r;
        var dst = (float*)NativeMemory.Alloc((nuint)(total * sizeof(float)));
        _synthKvB!.Add((nint)dst);
        for (int hh = 0; hh < h; hh++)
        {
            float* headBase = dst + (long)hh * rowsPerHead * r;
            for (int i = 0; i < nope; i++)
                for (int c = 0; c < r; c++)
                    headBase[(long)i * r + c] = kbF[((long)hh * r + c) * nope + i];
            for (int j = 0; j < v; j++)
                for (int c = 0; c < r; c++)
                    headBase[(long)(nope + j) * r + c] = vbF[((long)hh * v + j) * r + c];
        }
        return new TensorRef($"blk.{layer}.attn_kv_b.weight(split)", kb, DType.Float32, (byte*)dst);
    }

    /// <summary>
    /// Compacts an MLA attention output from this class's zero-padded per-head width
    /// (<c>_maxHeadDim</c>, see <see cref="MlaComputeQkv"/>) down to the REAL per-head V width
    /// (<c>_mlaVDim</c>) that <c>_wo</c>'s actual GGUF shape expects
    /// (<c>n_head * n_embd_head_v_mla</c>, not <c>n_head * _maxHeadDim</c>). The dropped tail is
    /// always exactly zero by construction, so this is a lossless truncation, not an approximation.
    /// </summary>
    private void MlaCompactAttnOut(float* attnOutPadded, float* attnOutCompact)
    {
        for (int h = 0; h < _numHeads; h++)
            Copy(attnOutCompact + (long)h * _mlaVDim, attnOutPadded + (long)h * _maxHeadDim, _mlaVDim);
    }

    /// <summary>
    /// Batched (N-token) sibling of <see cref="MlaCompactAttnOut"/> for <see cref="PrefillCore"/>:
    /// <paramref name="batchAttnOutPadded"/> is <c>N * (numHeads * _maxHeadDim)</c>-strided,
    /// <paramref name="batchAttnOutCompact"/> is <c>N * (numHeads * _mlaVDim)</c>-strided.
    /// </summary>
    private void MlaCompactAttnOutBatched(float* batchAttnOutPadded, float* batchAttnOutCompact, int N)
    {
        int paddedStride = _numHeads * _maxHeadDim;
        int compactStride = _numHeads * _mlaVDim;
        for (int n = 0; n < N; n++)
            MlaCompactAttnOut(batchAttnOutPadded + (long)n * paddedStride, batchAttnOutCompact + (long)n * compactStride);
    }

    /// <summary>
    /// Batched (N-token) sibling of <see cref="MlaComputeQkv"/> for <see cref="PrefillCore"/>:
    /// same per-token math and layout (see that method's doc comment), but Q/K-nope-and-V's three
    /// projections each run as ONE batched GEMM across all N tokens (via
    /// <see cref="MatMulBatchedCached"/>) instead of N separate MatVec calls, matching how the
    /// standard (non-MLA) path amortizes weight reads across a whole prefill chunk.
    /// <paramref name="batchQ"/>/<paramref name="batchK"/>/<paramref name="batchV"/> are each
    /// <c>N * (numHeads * _maxHeadDim)</c>-strided, matching PrefillCore's existing batch buffers.
    /// </summary>
    private void MlaComputeQkvBatched(int layer, float* batchNorm, int N, float* batchQ, float* batchK, float* batchV)
    {
        int qDimMla = _numHeads * _headDim;
        int kvCmprPeDim = _mlaKvLoraRank + _ropeDim;
        int decompDim = _numHeads * (_mlaNopeDim + _mlaVDim);

        var batchQRaw = (float*)NativeMemory.AllocZeroed((nuint)((long)N * qDimMla * sizeof(float)));
        var batchKvCmprPe = (float*)NativeMemory.AllocZeroed((nuint)((long)N * kvCmprPeDim * sizeof(float)));
        var batchKvCmprNormed = (float*)NativeMemory.AllocZeroed((nuint)((long)N * _mlaKvLoraRank * sizeof(float)));
        var batchDecompressed = (float*)NativeMemory.AllocZeroed((nuint)((long)N * decompDim * sizeof(float)));
        try
        {
            if (_wQa is not null)
            {
                var batchQLora = (float*)NativeMemory.AllocZeroed((nuint)((long)N * _qLoraRank * sizeof(float)));
                try
                {
                    MatMulBatchedCached(batchQLora, in _wQa[layer], batchNorm, N, _qLoraRank, _embDim);
                    var qaNorm = GetNormWeight(_qANorm![layer]);
                    for (int n = 0; n < N; n++)
                        FastNorm(batchQLora + (long)n * _qLoraRank, batchQLora + (long)n * _qLoraRank, qaNorm, null, _qLoraRank, _hp.RmsNormEps);
                    MatMulBatchedCached(batchQRaw, in _wQb![layer], batchQLora, N, qDimMla, _qLoraRank);
                }
                finally { NativeMemory.Free(batchQLora); }
            }
            else
                MatMulBatchedCached(batchQRaw, in _wq[layer], batchNorm, N, qDimMla, _embDim);
            MatMulBatchedCached(batchKvCmprPe, in _wKvAMqa![layer], batchNorm, N, kvCmprPeDim, _embDim);

            if (s_mlaTrace && layer == 0)
            {
                double sFull = 0, sView = 0;
                for (int n = 0; n < N; n++)
                {
                    float* row = batchKvCmprPe + (long)n * kvCmprPeDim;
                    for (int d = 0; d < kvCmprPeDim; d++) sFull += row[d];
                    for (int d = 0; d < _mlaKvLoraRank; d++) sView += row[d];
                }
                Console.Error.WriteLine($"[MLA-TRACE] L0 kv_cmpr_pe(full576) sum={sFull:F6} kv_cmpr(view512,pre-norm) sum={sView:F6}");
                Console.Error.WriteLine($"[MLA-TRACE] L0 tok0 kv_cmpr_pe first3=[{batchKvCmprPe[0]:F4},{batchKvCmprPe[1]:F4},{batchKvCmprPe[2]:F4}] last3=[{batchKvCmprPe[kvCmprPeDim-3]:F4},{batchKvCmprPe[kvCmprPeDim-2]:F4},{batchKvCmprPe[kvCmprPeDim-1]:F4}]");
            }

            var kvANormW = GetNormWeight(_kvANorm![layer]);
            for (int n = 0; n < N; n++)
            {
                float* src = batchKvCmprPe + (long)n * kvCmprPeDim;
                float* dst = batchKvCmprNormed + (long)n * _mlaKvLoraRank;
                FastNorm(dst, src, kvANormW, null, _mlaKvLoraRank, _hp.RmsNormEps);
            }

            if (s_mlaTrace)
            {
                double s = 0;
                for (int n = 0; n < N; n++)
                    for (int d = 0; d < _mlaKvLoraRank; d++)
                        s += batchKvCmprNormed[(long)n * _mlaKvLoraRank + d];
                Console.Error.WriteLine($"[MLA-TRACE] L{layer} kv_cmpr(post-norm) sum={s:F6}");
            }

            MatMulBatchedCached(batchDecompressed, in _wKvB![layer], batchKvCmprNormed, N, decompDim, _mlaKvLoraRank);

            int decompStride = _mlaNopeDim + _mlaVDim;
            int qStride = _numHeads * _maxHeadDim;
            for (int n = 0; n < N; n++)
            {
                float* qRawTok = batchQRaw + (long)n * qDimMla;
                float* qTok = batchQ + (long)n * qStride;
                float* kTok = batchK + (long)n * qStride;
                float* vTok = batchV + (long)n * qStride;
                float* kPe = batchKvCmprPe + (long)n * kvCmprPeDim + _mlaKvLoraRank; // MQA: shared across heads
                float* decompTok = batchDecompressed + (long)n * decompDim;

                for (int h = 0; h < _numHeads; h++)
                {
                    float* qSrc = qRawTok + (long)h * _headDim;   // ggml [nope, rope]
                    float* qDst = qTok + (long)h * _maxHeadDim;   // this class's [rope, nope]
                    Copy(qDst, qSrc + _mlaNopeDim, _ropeDim);
                    Copy(qDst + _ropeDim, qSrc, _mlaNopeDim);

                    float* kHead = kTok + (long)h * _maxHeadDim;
                    float* vHead = vTok + (long)h * _maxHeadDim;
                    float* decompHead = decompTok + (long)h * decompStride;

                    Copy(kHead, kPe, _ropeDim);
                    Copy(kHead + _ropeDim, decompHead, _mlaNopeDim);

                    Copy(vHead, decompHead + _mlaNopeDim, _mlaVDim);
                    if (_mlaVDim < _maxHeadDim)
                        new Span<float>(vHead + _mlaVDim, _maxHeadDim - _mlaVDim).Clear();
                }
            }
        }
        finally
        {
            NativeMemory.Free(batchQRaw);
            NativeMemory.Free(batchKvCmprPe);
            NativeMemory.Free(batchKvCmprNormed);
            NativeMemory.Free(batchDecompressed);
        }
    }

    private static float L2Norm(float* x, int n)
    {
        double s = 0;
        for (int i = 0; i < n; i++) { double v = x[i]; s += v * v; }
        return (float)Math.Sqrt(s);
    }


    private void EmitNormTrace(int token, int position,
        float embNorm, float preFinalNorm, float postFinalNorm)
    {
        // Top-1 logit + index
        int topIdx = 0; float topVal = float.MinValue;
        for (int i = 0; i < _hp.VocabSize; i++)
            if (_logits[i] > topVal) { topVal = _logits[i]; topIdx = i; }

        var sb = new System.Text.StringBuilder(2048);
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        sb.Append("[norms pos=").Append(position)
          .Append(" tok=").Append(token)
          .Append(" emb=").Append(embNorm.ToString("F2", inv));
        for (int i = 0; i < _hp.NumLayers; i++)
        {
            sb.Append(" L").Append(i).Append(":a=")
              .Append(_normTraceAttn![i].ToString("F1", inv))
              .Append("/f=").Append(_normTraceFfn![i].ToString("F1", inv));
        }
        sb.Append(" preFN=").Append(preFinalNorm.ToString("F2", inv))
          .Append(" postFN=").Append(postFinalNorm.ToString("F2", inv))
          .Append(" top=").Append(topIdx)
          .Append('@').Append(topVal.ToString("F2", inv));
        Console.Error.WriteLine(sb.ToString());
    }

}

