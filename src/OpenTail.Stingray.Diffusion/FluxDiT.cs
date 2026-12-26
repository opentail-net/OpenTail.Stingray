using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// FLUX Multi-Modal Diffusion Transformer (MM-DiT) forward pass.
///
/// Architecture (FLUX.1-schnell / FLUX.1-dev):
///   img_in:     Linear(64, 3072)           — project image patches
///   txt_in:     Linear(4096, 3072)          — project T5 text embeddings
///   time_in:    Timestep MLP → [3072]
///   vector_in:  Pooled CLIP MLP → [3072]
///   double_blocks × 19: img/txt separate streams with cross-attention
///   single_blocks × 38: concatenated img+txt stream
///   final_layer: AdaLN + Linear(3072, 64)
///
/// Chroma runs through the same blocks (<see cref="FluxParams.HasModulationTable"/>), and so does Chroma Radiance (<see cref="FluxParams.IsPixelSpace"/>).
/// <see cref="Forward"/> runs on the processor, <see cref="ForwardGpu"/> on a graphics device.
/// </summary>
public sealed class FluxDiT : IDisposable
{
    private readonly IWeightLoader _weights;
    private readonly CachedWeightReader _reader;
    private readonly QuantizedWeightCache _linear;
    private readonly FluxParams _p;
    private readonly IComputeBackend? _backend;
    private bool _disposed;

    // Invariant prompt and RoPE caches across denoising steps
    private float[]? _cachedPooledEmbed;
    private float[]? _cachedVProj;
    private float? _cachedGuidance;
    private float[]? _cachedGProj;
    private float[]? _cachedTxtEmbeds;
    private float[]? _cachedTxtHidden;
    private int[]? _cachedAllIds;
    private (float[] C, float[] S)? _cachedAllRope;

    public FluxParams Params => _p;

    public FluxDiT(GgufModel model, FluxParams p, IComputeBackend? backend) : this(new GgufWeightLoader(model), p, backend) { }

    /// <param name="weights">Closed with this object.</param>
    public FluxDiT(IWeightLoader weights, FluxParams p, IComputeBackend? backend)
    {
        (_weights, _p, _backend) = (weights, p, backend);
        _reader = new CachedWeightReader(weights, "");
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _linear = new QuantizedWeightCache(weights, budgetBytes: 0);
    }

    private FluxGpuWeights? _gpuWeightsResident;
    private CoreTensor? _cachedTxtGpu;

    /// <summary>
    /// Diagnostic-only hook for bisecting the GPU-resident forward pass: invoked with (stageName,
    /// tensor, elementCount) at key checkpoints inside <see cref="ForwardGpu"/> when non-null. Zero
    /// overhead / zero behavior change when unset (the default). Not for production use.
    /// </summary>
    internal static Action<string, CoreTensor, int>? DebugHook;

    public FluxGpuWeights GetOrCreateGpuWeights()
    {
        if (_backend is null || _backend is CpuBackend)
            throw new InvalidOperationException("No GPU compute backend configured for FluxDiT GPU residency.");
        return _gpuWeightsResident ??= new FluxGpuWeights(_backend, _weights, _p);
    }

    // ── Entry point ───────────────────────────────────────────────────────

    /// <summary>
    /// Single denoising forward pass.
    /// Returns predicted velocity field (same shape as <paramref name="imgLatent"/>).
    /// </summary>
    /// <param name="imgLatent">Packed image patches [nImg, inChannels] (= [H/2·W/2, 64]).</param>
    /// <param name="imgIds">Patch (row,col) position ids [nImg, 2].</param>
    /// <param name="txtEmbeds">T5 text embeddings [nTxt, 4096].</param>
    /// <param name="txtIds">Text token ids (all zero for FLUX) [nTxt, 2].</param>
    /// <param name="pooledEmbed">CLIP pooled embed [768].</param>
    /// <param name="timestep">Scalar timestep ∈ [0, 1].</param>
    /// <param name="guidance">Guidance scale (ignored for schnell, used by dev).</param>
    public float[] Forward(
        float[] imgLatent, int[] imgIds,
        float[] txtEmbeds, int[] txtIds,
        float[] pooledEmbed,
        float timestep, float guidance = 3.5f)
    {
        int nTxt = txtIds.Length / 2;
        // One table of places for the whole sequence: the text's (all zero), then the picture's.
        var allIds = new int[txtIds.Length + imgIds.Length];
        imgIds.CopyTo(allIds, nTxt * 2);
        return Forward(imgLatent, txtEmbeds, GetAllRope(allIds, allIds.Length / 2), ComputeVec(timestep, pooledEmbed, guidance));
    }

    /// <param name="rope">Of the text's rows, then the picture's.</param>
    /// <param name="conditioning">The conditioning vector [hidden], or the table [rows, hidden] of a model that has one.</param>
    /// <returns>What the last layer makes of the picture's rows, or for <see cref="FluxParams.IsPixelSpace"/> those rows themselves.</returns>
    internal float[] Forward(float[] imgLatent, float[] txtEmbeds, (float[] C, float[] S) rope, float[] conditioning)
    {
        int nImg = imgLatent.Length / _p.InChannels, nTxt = txtEmbeds.Length / _p.ContextDim, d = _p.HiddenSize, nSeq = nTxt + nImg;
        using var ws = new Workspace(nSeq, nImg, nTxt, d);

        float[] txtHidden = GetProjectedTxt(txtEmbeds, nTxt);
        float[] imgHidden = ProjectImg(imgLatent, nImg);
        for (int i = 0; i < _p.DoubleBlocks; i++)
            DoubleBlock(i, imgHidden, txtHidden, conditioning, rope.C, rope.S, nImg, nTxt, ws);

        // One stream from here: the text first, then the picture.
        var x = new float[nSeq * d];
        txtHidden.CopyTo(x, 0);
        imgHidden.CopyTo(x, nTxt * d);
        for (int i = 0; i < _p.SingleBlocks; i++)
            SingleBlock(i, x, conditioning, rope.C, rope.S, nSeq, nTxt, nImg, ws);

        imgHidden = x.AsSpan(nTxt * d, nImg * d).ToArray();
        return _p.IsPixelSpace ? imgHidden : FinalLayer(imgHidden, conditioning, nImg, ws);
    }

    /// <summary>Projects a prompt once, as it is the same at every step.</summary>
    public void PrecomputeTxtGpu(
        float[] txtEmbeds,
        FluxGpuWorkspace ws,
        FluxGpuWeights weights,
        IVisionOpsBackend visionOps)
    {
        if (_cachedTxtGpu is not null) visionOps.Free(_cachedTxtGpu);
        _cachedTxtGpu = ProjectTxtGpu(txtEmbeds, ws.NumTxt, weights, visionOps);
        _cachedTxtEmbeds = txtEmbeds;
    }

    /// <param name="room">Rows of the result, at least as many as the prompt has.</param>
    internal CoreTensor ProjectTxtGpu(float[] txtEmbeds, int room, FluxGpuWeights weights, IVisionOpsBackend visionOps)
    {
        int nTxt = txtEmbeds.Length / _p.ContextDim, d = _p.HiddenSize;
        using var txtGpu = visionOps.Upload(txtEmbeds, TensorShape.D2(nTxt, _p.ContextDim), exact: true);
        var projected = visionOps.Allocate(TensorShape.D2(room, d));
        visionOps.Sgemm(projected, txtGpu, weights.TxtInWeight, nTxt, _p.ContextDim, d);
        ((IImageOpsBackend)visionOps).AddRowBroadcastInPlace(projected, weights.TxtInBias, nTxt, d);
        return projected;
    }

    /// <summary>
    /// One pass with everything on the device: <see cref="FluxGpuWeights"/> and <see cref="FluxGpuWorkspace"/> hold the weights and buffers.
    /// </summary>
    public CoreTensor ForwardGpu(
        CoreTensor imgLatentGpu,
        float[] txtEmbeds,
        float[] pooledEmbed,
        float timestep,
        float guidance,
        FluxGpuWorkspace ws,
        FluxGpuWeights weights,
        IVisionOpsBackend visionOps)
    {
        // SiLU comes before every layer that reads the conditioning vector, so it is taken here once.
        float[] vec = ComputeVec(timestep, pooledEmbed, guidance);
        DiffusionOps.SiluInPlace(vec);
        if (_cachedTxtGpu is null || !ReferenceEquals(_cachedTxtEmbeds, txtEmbeds))
            PrecomputeTxtGpu(txtEmbeds, ws, weights, visionOps);
        return ForwardGpu(imgLatentGpu, _cachedTxtGpu!, vec, ws, weights, visionOps);
    }

    /// <param name="txtGpu">From <see cref="ProjectTxtGpu"/>, with as many rows as the workspace has room for.</param>
    /// <param name="conditioning">The conditioning vector after SiLU, or the table of a model that has one.</param>
    /// <returns>As the processor's <see cref="Forward(float[], float[], ValueTuple{float[], float[]}, float[])"/>.</returns>
    internal CoreTensor ForwardGpu(CoreTensor imgLatentGpu, CoreTensor txtGpu, float[] conditioning, FluxGpuWorkspace ws, FluxGpuWeights weights, IVisionOpsBackend visionOps)
    {
        var imageOps = (IImageOpsBackend)visionOps;
        int nImg = ws.NumImg;
        int nTxt = ws.NumTxt;
        int d = ws.Dim;

        // 1. Written directly into memory that the device sees
        visionOps.WritePinned(ws.VecGpu, conditioning);
        var vecGpu = ws.VecGpu;

        // 2. Input projections on GPU
        // Image patch input projection: imgLatent [nImg, 64] -> imgHidden [nImg, d]
        visionOps.Sgemm(ws.ImgHidden, imgLatentGpu, weights.ImgInWeight, nImg, _p.InChannels, d);
        imageOps.AddRowBroadcastInPlace(ws.ImgHidden, weights.ImgInBias, nImg, d);
        DebugHook?.Invoke("ImgHidden_afterImgIn", ws.ImgHidden, nImg * d);

        imageOps.ScaleInPlace(ws.TxtHidden, 0f);
        visionOps.AddInPlace(ws.TxtHidden, txtGpu);
        DebugHook?.Invoke("TxtHidden_afterCopy", ws.TxtHidden, nTxt * d);

        // 3. Double stream blocks (0..18). Each block is its own BeginBatch/EndBatch (one Vulkan
        // command buffer + one fence wait per block) rather than one command buffer for the whole
        // step: a single ~160s-per-step monolithic submission was found to starve the OS GPU
        // scheduler's ability to interleave the desktop compositor on this shared iGPU, freezing
        // the UI for the run's duration (see PerformanceLeague.md's 2026-09-13 entry). Per-block
        // batching still eliminates the original per-matmul host round-trips (the actual
        // perf-killer) while giving the OS a submission point roughly every ~2-3s instead of ~160s.
        // 3. Double stream blocks (0..18). Chunked submission (2 blocks per batch)
        // reduces fence wait synchronization stalls by 50% while maintaining ~1.0-1.5s
        // submission granularity to keep desktop composition smooth.
        const int doubleChunk = 2;
        for (int i = 0; i < _p.DoubleBlocks; i += doubleChunk)
        {
            int end = Math.Min(i + doubleChunk, _p.DoubleBlocks);
            imageOps.BeginBatch();
            for (int b = i; b < end; b++)
            {
                DoubleBlockGpu(b, ws, weights.DoubleBlocks[b], vecGpu, visionOps, imageOps);
            }
            if (end == _p.DoubleBlocks)
            {
                // 4. Concatenate txt + img -> X [nSeq, d] inside final double-block batch
                visionOps.FluxConcatTxtImg(ws.TxtHidden, ws.ImgHidden, ws.X, nTxt, nImg, d);
            }
            imageOps.EndBatch();
            if (DebugHook is not null)
            {
                for (int b = i; b < end; b++)
                {
                    if (b == 0 || b == _p.DoubleBlocks - 1)
                    {
                        DebugHook.Invoke($"ImgHidden_afterDouble{b}", ws.ImgHidden, nImg * d);
                        DebugHook.Invoke($"TxtHidden_afterDouble{b}", ws.TxtHidden, nTxt * d);
                    }
                }
                if (end == _p.DoubleBlocks)
                    DebugHook.Invoke("X_afterConcat", ws.X, (nTxt + nImg) * d);
            }
        }

        // 5. Single stream blocks (0..37) -- chunked submission (2 blocks per batch).
        const int singleChunk = 2;
        for (int i = 0; i < _p.SingleBlocks; i += singleChunk)
        {
            int end = Math.Min(i + singleChunk, _p.SingleBlocks);
            imageOps.BeginBatch();
            for (int b = i; b < end; b++)
            {
                SingleBlockGpu(b, ws, weights.SingleBlocks[b], vecGpu, visionOps, imageOps);
            }
            if (end == _p.SingleBlocks)
            {
                // 6. Slice img portion from X
                visionOps.FluxSliceImg(ws.X, ws.ImgHidden, nTxt, nImg, d);

                // 7. Final layer directly pipelined in the GPU command buffer
                if (!_p.IsPixelSpace)
                {
                    var (mod, at) = ModulationGpu(ws.FinalMod, weights.FinalMod, _p.FinalModulation, 2, vecGpu, visionOps);
                    visionOps.AdaLNModulate(ws.NormedImg, ws.ImgHidden, mod, nImg, d, shiftOffset: at, scaleOffset: at + d, isRmsNorm: !s_fluxLayerNormFinal, eps: 1e-6f);

                    visionOps.Sgemm(ws.FinalOut, ws.NormedImg, weights.FinalLinearWeight!, nImg, d, _p.OutChannels);
                    imageOps.AddRowBroadcastInPlace(ws.FinalOut, weights.FinalLinearBias!, nImg, _p.OutChannels);
                }
            }
            imageOps.EndBatch();
            if (DebugHook is not null)
            {
                for (int b = i; b < end; b++)
                {
                    if (b == 0 || b == _p.SingleBlocks - 1)
                        DebugHook.Invoke($"X_afterSingle{b}", ws.X, (nTxt + nImg) * d);
                }
                if (end == _p.SingleBlocks)
                    DebugHook.Invoke("NormedImg_final", ws.NormedImg, nImg * d);
            }
        }

        return _p.IsPixelSpace ? ws.ImgHidden : ws.FinalOut;
    }

    /// <summary>A layer's shifts, scales and gates, and where they start: from its own modulation layer, or in the table that the whole model shares.</summary>
    /// <param name="own">The layer's own weights, null for a model with a table.</param>
    /// <param name="row">Their first row in the table, and <paramref name="count"/> how many.</param>
    private (CoreTensor Values, int At) ModulationGpu(CoreTensor buffer, FluxGpuWeights.Modulation? own, int row, int count, CoreTensor vecGpu, IVisionOpsBackend visionOps)
    {
        int d = _p.HiddenSize;
        if (own is null) return (vecGpu, row * d);
        visionOps.Sgemm(buffer, vecGpu, own.Weight, 1, d, d * count);
        ((IImageOpsBackend)visionOps).AddRowBroadcastInPlace(buffer, own.Bias, 1, d * count);
        return (buffer, 0);
    }

    internal void DoubleBlockGpu(
        int idx,
        FluxGpuWorkspace ws,
        FluxGpuWeights.DoubleBlockGpuWeights bw,
        CoreTensor vecGpu,
        IVisionOpsBackend visionOps,
        IImageOpsBackend imageOps)
    {
        int d = ws.Dim;
        int nImg = ws.NumImg;
        int nTxt = ws.NumTxt;
        int nSeq = ws.NumSeq;
        int nh = _p.NumHeads;
        int hd = _p.HeadDim;

        bool dbg = DebugHook is not null && idx == 0;

        // Shift, scale and gate for the attention, then for the MLP
        var (imgMod, img) = ModulationGpu(ws.ImgMod, bw.ImgMod, _p.PictureModulation(idx), 6, vecGpu, visionOps);
        var (txtMod, txt) = ModulationGpu(ws.TxtMod, bw.TxtMod, _p.TextModulation(idx), 6, vecGpu, visionOps);
        if (dbg) DebugHook!.Invoke("d0_TxtMod", ws.TxtMod, d * 6);

        // Normalize txt & img
        visionOps.AdaLNModulate(ws.NormedTxt, ws.TxtHidden, txtMod, nTxt, d, shiftOffset: txt, scaleOffset: txt + d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);
        if (dbg) DebugHook!.Invoke("d0_NormedTxt", ws.NormedTxt, nTxt * d);
        visionOps.AdaLNModulate(ws.NormedImg, ws.ImgHidden, imgMod, nImg, d, shiftOffset: img, scaleOffset: img + d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);

        // QKV projections
        visionOps.Sgemm(ws.QkvTxt, ws.NormedTxt, bw.TxtAttnQkv, nTxt, d, d * 3);
        imageOps.AddRowBroadcastInPlace(ws.QkvTxt, bw.TxtAttnQkvBias, nTxt, d * 3);
        if (dbg) DebugHook!.Invoke("d0_QkvTxt", ws.QkvTxt, nTxt * d * 3);
        visionOps.FluxUnpackQkv(ws.QkvTxt, ws.Q, ws.K, ws.V, nTxt, d, dstTokenOffset: 0);
        if (dbg) DebugHook!.Invoke("d0_Q_afterTxtUnpack", ws.Q, nSeq * d);
        visionOps.QKNorm(ws.Q, ws.K, bw.TxtQkNormQScale, bw.TxtQkNormKScale, nTxt, nh, hd, eps: _p.QkNormEps, startToken: 0);
        if (dbg) DebugHook!.Invoke("d0_Q_afterTxtQKNorm", ws.Q, nSeq * d);

        visionOps.Sgemm(ws.QkvImg, ws.NormedImg, bw.ImgAttnQkv, nImg, d, d * 3);
        imageOps.AddRowBroadcastInPlace(ws.QkvImg, bw.ImgAttnQkvBias, nImg, d * 3);
        visionOps.FluxUnpackQkv(ws.QkvImg, ws.Q, ws.K, ws.V, nImg, d, dstTokenOffset: nTxt);
        visionOps.QKNorm(ws.Q, ws.K, bw.ImgQkNormQScale, bw.ImgQkNormKScale, nImg, nh, hd, eps: _p.QkNormEps, startToken: nTxt);

        // 2D RoPE; the text's turns are none unless the model numbers its words
        visionOps.Flux2DRoPE(ws.Q, ws.K, ws.RopeCos, ws.RopeSin, startToken: 0, tokenCount: nSeq, nh, hd);
        if (dbg) DebugHook!.Invoke("d0_Q_afterRoPE", ws.Q, nSeq * d);

        // Joint multi-head attention (tiled flash-attention for headDim=128)
        imageOps.MultiHeadAttentionTiled(ws.AttnOut, ws.Q, ws.K, ws.V, nSeq, nSeq, nh, hd);
        if (dbg) DebugHook!.Invoke("d0_AttnOut", ws.AttnOut, nSeq * d);

        // Txt proj + residual
        visionOps.Sgemm(ws.OutTxt, ws.AttnOut, bw.TxtAttnProjWeight, nTxt, d, d);
        if (dbg) DebugHook!.Invoke("d0_OutTxt_afterProj", ws.OutTxt, nTxt * d);
        imageOps.AddRowBroadcastInPlace(ws.OutTxt, bw.TxtAttnProjBias, nTxt, d);
        if (dbg) DebugHook!.Invoke("d0_OutTxt_afterBias", ws.OutTxt, nTxt * d);
        visionOps.ScaleGateAdd(ws.TxtHidden, ws.OutTxt, txtMod, nTxt, d, gateOffset: txt + 2 * d);
        if (dbg) DebugHook!.Invoke("d0_TxtHidden_afterAttnResidual", ws.TxtHidden, nTxt * d);

        // Txt MLP
        visionOps.AdaLNModulate(ws.NormedTxt, ws.TxtHidden, txtMod, nTxt, d, shiftOffset: txt + 3 * d, scaleOffset: txt + 4 * d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);
        if (dbg) DebugHook!.Invoke("d0_NormedTxt_mlp", ws.NormedTxt, nTxt * d);
        visionOps.Sgemm(ws.MlpBuf, ws.NormedTxt, bw.TxtMlp0Weight, nTxt, d, d * 4);
        if (dbg) DebugHook!.Invoke("d0_MlpBuf_afterSgemm0", ws.MlpBuf, nTxt * d * 4);
        imageOps.AddRowBroadcastInPlace(ws.MlpBuf, bw.TxtMlp0Bias, nTxt, d * 4);
        if (dbg) DebugHook!.Invoke("d0_MlpBuf_afterBias0", ws.MlpBuf, nTxt * d * 4);
        visionOps.VisionGeluInPlace(ws.MlpBuf);
        if (dbg) DebugHook!.Invoke("d0_MlpBuf_afterGelu", ws.MlpBuf, nTxt * d * 4);
        visionOps.Sgemm(ws.OutTxt, ws.MlpBuf, bw.TxtMlp2Weight, nTxt, d * 4, d);
        if (dbg) DebugHook!.Invoke("d0_OutTxt_afterMlp2", ws.OutTxt, nTxt * d);
        imageOps.AddRowBroadcastInPlace(ws.OutTxt, bw.TxtMlp2Bias, nTxt, d);
        if (dbg) DebugHook!.Invoke("d0_OutTxt_afterMlp2Bias", ws.OutTxt, nTxt * d);
        visionOps.ScaleGateAdd(ws.TxtHidden, ws.OutTxt, txtMod, nTxt, d, gateOffset: txt + 5 * d);
        if (dbg) DebugHook!.Invoke("d0_TxtHidden_afterMlpResidual", ws.TxtHidden, nTxt * d);

        // Img proj + residual
        visionOps.FluxSliceImg(ws.AttnOut, ws.NormedImg, nTxt, nImg, d);
        visionOps.Sgemm(ws.OutImg, ws.NormedImg, bw.ImgAttnProjWeight, nImg, d, d);
        imageOps.AddRowBroadcastInPlace(ws.OutImg, bw.ImgAttnProjBias, nImg, d);
        visionOps.ScaleGateAdd(ws.ImgHidden, ws.OutImg, imgMod, nImg, d, gateOffset: img + 2 * d);

        // Img MLP
        visionOps.AdaLNModulate(ws.NormedImg, ws.ImgHidden, imgMod, nImg, d, shiftOffset: img + 3 * d, scaleOffset: img + 4 * d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);
        visionOps.Sgemm(ws.MlpBuf, ws.NormedImg, bw.ImgMlp0Weight, nImg, d, d * 4);
        imageOps.AddRowBroadcastInPlace(ws.MlpBuf, bw.ImgMlp0Bias, nImg, d * 4);
        visionOps.VisionGeluInPlace(ws.MlpBuf);
        visionOps.Sgemm(ws.OutImg, ws.MlpBuf, bw.ImgMlp2Weight, nImg, d * 4, d);
        imageOps.AddRowBroadcastInPlace(ws.OutImg, bw.ImgMlp2Bias, nImg, d);
        visionOps.ScaleGateAdd(ws.ImgHidden, ws.OutImg, imgMod, nImg, d, gateOffset: img + 5 * d);
    }

    internal void SingleBlockGpu(
        int idx,
        FluxGpuWorkspace ws,
        FluxGpuWeights.SingleBlockGpuWeights bw,
        CoreTensor vecGpu,
        IVisionOpsBackend visionOps,
        IImageOpsBackend imageOps)
    {
        int d = ws.Dim;
        int nSeq = ws.NumSeq;
        int nh = _p.NumHeads;
        int hd = _p.HeadDim;

        // Shift, scale and gate
        var (mod, at) = ModulationGpu(ws.SingleMod, bw.Mod, _p.SingleModulation(idx), 3, vecGpu, visionOps);

        // Modulate x into ws.NormedSeq
        visionOps.AdaLNModulate(ws.NormedSeq, ws.X, mod, nSeq, d, shiftOffset: at, scaleOffset: at + d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);

        // Fused linear1 into ws.Lin1 [nSeq, 7d]
        visionOps.Sgemm(ws.Lin1, ws.NormedSeq, bw.Linear1Weight, nSeq, d, d * 7);
        imageOps.AddRowBroadcastInPlace(ws.Lin1, bw.Linear1Bias, nSeq, d * 7);

        // Unpack lin1 into Q, K, V and MLP
        visionOps.FluxUnpackSingleLin1(ws.Lin1, ws.Q, ws.K, ws.V, ws.MlpBuf, nSeq, d);

        // QK norm
        visionOps.QKNorm(ws.Q, ws.K, bw.QkNormQScale, bw.QkNormKScale, nSeq, nh, hd, eps: _p.QkNormEps, startToken: 0);

        // 2D RoPE on full sequence
        visionOps.Flux2DRoPE(ws.Q, ws.K, ws.RopeCos, ws.RopeSin, startToken: 0, tokenCount: nSeq, nh, hd);

        // Self-attention into ws.AttnOut [nSeq, d] (tiled flash-attention for headDim=128)
        imageOps.MultiHeadAttentionTiled(ws.AttnOut, ws.Q, ws.K, ws.V, nSeq, nSeq, nh, hd);

        // GELU on MLP portion
        visionOps.VisionGeluInPlace(ws.MlpBuf);

        // Concat AttnOut [nSeq, d] and Mlp [nSeq, 4d] per-token into ws.Combined [nSeq, 5d]
        visionOps.FluxConcatAttnMlp(ws.AttnOut, ws.MlpBuf, ws.Combined, nSeq, d);

        // linear2: ws.Combined [nSeq, 5d] -> ws.AttnOut [nSeq, d]
        visionOps.Sgemm(ws.AttnOut, ws.Combined, bw.Linear2Weight, nSeq, d * 5, d);
        imageOps.AddRowBroadcastInPlace(ws.AttnOut, bw.Linear2Bias, nSeq, d);

        // Gate and residual
        visionOps.ScaleGateAdd(ws.X, ws.AttnOut, mod, nSeq, d, gateOffset: at + 2 * d);
    }

    // ── Workspace for zero-copy memory reuse ───────────────────────────────

    private sealed class Workspace : IDisposable
    {
        public readonly float[] Q;
        public readonly float[] K;
        public readonly float[] V;
        public readonly float[] AttnOut;
        public readonly float[] Lin1;
        public readonly float[] Combined;
        public readonly float[] NormedImg;
        public readonly float[] NormedTxt;
        public readonly float[] QkvTxt;
        public readonly float[] QkvImg;
        public readonly float[] OutTxt;
        public readonly float[] OutImg;
        public readonly float[] MlpBuf;

        public Workspace(int nSeq, int nImg, int nTxt, int d)
        {
            Q = ArrayPool<float>.Shared.Rent(nSeq * d);
            K = ArrayPool<float>.Shared.Rent(nSeq * d);
            V = ArrayPool<float>.Shared.Rent(nSeq * d);
            AttnOut = ArrayPool<float>.Shared.Rent(nSeq * d);
            Lin1 = ArrayPool<float>.Shared.Rent(nSeq * 7 * d);
            Combined = ArrayPool<float>.Shared.Rent(nSeq * 5 * d);
            NormedImg = ArrayPool<float>.Shared.Rent(nImg * d);
            NormedTxt = ArrayPool<float>.Shared.Rent(nTxt * d);
            QkvTxt = ArrayPool<float>.Shared.Rent(nTxt * 3 * d);
            QkvImg = ArrayPool<float>.Shared.Rent(nImg * 3 * d);
            OutTxt = ArrayPool<float>.Shared.Rent(nTxt * d);
            OutImg = ArrayPool<float>.Shared.Rent(nImg * d);
            int maxMlp = Math.Max(nSeq, Math.Max(nImg, nTxt)) * 4 * d;
            MlpBuf = ArrayPool<float>.Shared.Rent(maxMlp);
        }

        public void Dispose()
        {
            ArrayPool<float>.Shared.Return(Q);
            ArrayPool<float>.Shared.Return(K);
            ArrayPool<float>.Shared.Return(V);
            ArrayPool<float>.Shared.Return(AttnOut);
            ArrayPool<float>.Shared.Return(Lin1);
            ArrayPool<float>.Shared.Return(Combined);
            ArrayPool<float>.Shared.Return(NormedImg);
            ArrayPool<float>.Shared.Return(NormedTxt);
            ArrayPool<float>.Shared.Return(QkvTxt);
            ArrayPool<float>.Shared.Return(QkvImg);
            ArrayPool<float>.Shared.Return(OutTxt);
            ArrayPool<float>.Shared.Return(OutImg);
            ArrayPool<float>.Shared.Return(MlpBuf);
        }
    }

    // ── Conditioning embedding ────────────────────────────────────────────

    /// <summary>Internal (not private) so <c>Flux1VecEmbedGoldenTests</c> can call it directly for
    /// golden-parity verification against <c>scripts/flux1_vec_embed_ref.py</c> -- same pattern as
    /// SD3.5's own timestep+pooled conditioning-vector golden check.</summary>
    internal float[] ComputeVec(float timestep, float[] pooled, float guidance)
    {
        int d = _p.HiddenSize;

        // Timestep sinusoidal embedding → MLP → [d]
        float[] tEmb  = TimestepEmbedding(timestep, 256);
        float[] tProj = MlpProj("time_in", tEmb, 256, d);

        // CLIP pooled embedding → MLP → [d]
        float[] vProj;
        if (_cachedPooledEmbed != null && ReferenceEquals(_cachedPooledEmbed, pooled) && _cachedVProj != null)
        {
            vProj = _cachedVProj;
        }
        else
        {
            vProj = MlpProj("vector_in", pooled, _p.VecDim, d);
            _cachedPooledEmbed = pooled;
            _cachedVProj = vProj;
        }

        var vec = new float[d];
        for (int i = 0; i < d; i++) vec[i] = tProj[i] + vProj[i];

        if (_p.HasGuidanceIn)
        {
            float[] gProj;
            if (_cachedGuidance.HasValue && _cachedGuidance.Value == guidance && _cachedGProj != null)
            {
                gProj = _cachedGProj;
            }
            else
            {
                float[] gEmb  = TimestepEmbedding(guidance, 256);
                gProj = MlpProj("guidance_in", gEmb, 256, d);
                _cachedGuidance = guidance;
                _cachedGProj = gProj;
            }
            for (int i = 0; i < d; i++) vec[i] += gProj[i];
        }
        return vec;
    }

    private float[] ProjectImg(float[] imgLatent, int nImg) =>
        MatQ(imgLatent, nImg, _p.InChannels, _p.PictureInput + ".weight", _p.HiddenSize,
             W(_p.PictureInput + ".bias"));

    private float[] ProjectTxt(float[] txtEmb, int nTxt) =>
        MatQ(txtEmb, nTxt, _p.ContextDim, "txt_in.weight", _p.HiddenSize,
             W("txt_in.bias"));

    private float[] GetProjectedTxt(float[] txtEmb, int nTxt)
    {
        if (_cachedTxtEmbeds != null && ReferenceEquals(_cachedTxtEmbeds, txtEmb) && _cachedTxtHidden != null)
        {
            return (float[])_cachedTxtHidden.Clone();
        }
        float[] projected = ProjectTxt(txtEmb, nTxt);
        _cachedTxtEmbeds = txtEmb;
        _cachedTxtHidden = (float[])projected.Clone();
        return (float[])projected.Clone();
    }

    private (float[] C, float[] S) GetAllRope(int[] allIds, int nSeq)
    {
        if (_cachedAllIds != null && _cachedAllIds.Length == allIds.Length && _cachedAllRope.HasValue)
        {
            bool match = true;
            for (int i = 0; i < allIds.Length; i++)
            {
                if (_cachedAllIds[i] != allIds[i]) { match = false; break; }
            }
            if (match) return _cachedAllRope.Value;
        }
        var rope = Flux2DRoPE.BuildFreqs(allIds, nSeq, _p.HeadDim);
        _cachedAllIds = (int[])allIds.Clone();
        _cachedAllRope = rope;
        return rope;
    }

    // ── Double stream block ───────────────────────────────────────────────

    private void DoubleBlock(int idx,
        float[] img, float[] txt, float[] vec,
        float[] ropeC, float[] ropeS,
        int nImg, int nTxt, Workspace ws)
    {
        int d  = _p.HiddenSize;
        int nh = _p.NumHeads;
        int hd = _p.HeadDim;
        int nSeq = nTxt + nImg;
        string pi = $"double_blocks.{idx}";

        // Shift, scale and gate for the attention, then for the MLP
        float[] imgMod = Modulation($"{pi}.img_mod.lin", _p.PictureModulation(idx), vec, d, 6);
        float[] txtMod = Modulation($"{pi}.txt_mod.lin", _p.TextModulation(idx), vec, d, 6);

        // Normalize txt & img directly into ws buffers
        DiffusionOps.AdaLNModulate(ws.NormedTxt.AsSpan(0, nTxt * d), txt, txtMod.AsSpan(0, d), txtMod.AsSpan(d, d), nTxt, d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);
        DiffusionOps.AdaLNModulate(ws.NormedImg.AsSpan(0, nImg * d), img, imgMod.AsSpan(0, d), imgMod.AsSpan(d, d), nImg, d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);

        // Txt QKV: compute fused [nTxt, 3d] and unpack directly into rows [0..nTxt) of Q, K, V
        MatQ(ws.NormedTxt.AsSpan(0, nTxt * d), nTxt, d, $"{pi}.txt_attn.qkv.weight", d * 3, OptW($"{pi}.txt_attn.qkv.bias"), ws.QkvTxt.AsSpan(0, nTxt * d * 3));
        UnpackQkv(ws.QkvTxt, ws.Q, ws.K, ws.V, 0, nTxt, d);
        QKNorm($"{pi}.txt_attn.norm", ws.Q, ws.K, 0, nTxt, nh, hd);

        // Img QKV: compute fused [nImg, 3d] and unpack directly into rows [nTxt..nSeq) of Q, K, V
        MatQ(ws.NormedImg.AsSpan(0, nImg * d), nImg, d, $"{pi}.img_attn.qkv.weight", d * 3, OptW($"{pi}.img_attn.qkv.bias"), ws.QkvImg.AsSpan(0, nImg * d * 3));
        UnpackQkv(ws.QkvImg, ws.Q, ws.K, ws.V, nTxt, nImg, d);
        QKNorm($"{pi}.img_attn.norm", ws.Q, ws.K, nTxt, nImg, nh, hd);

        // 2D RoPE; the text's turns are none unless the model numbers its words
        Flux2DRoPE.ApplyInPlace(ws.Q, ropeC, ropeS, nSeq, nh, hd);
        Flux2DRoPE.ApplyInPlace(ws.K, ropeC, ropeS, nSeq, nh, hd);

        // Joint attention directly into ws.AttnOut [nSeq, d]
        DiffusionOps.MultiHeadAttention(ws.Q, ws.K, ws.V, ws.AttnOut.AsSpan(0, nSeq * d), nSeq, nSeq, nh, hd);

        // Project + residual for txt (tokens 0..nTxt)
        LinearBias($"{pi}.txt_attn.proj", ws.AttnOut.AsSpan(0, nTxt * d), nTxt, d, d, ws.OutTxt.AsSpan(0, nTxt * d));
        ScaleGateAdd(txt, ws.OutTxt, txtMod, nTxt, d, gateIdx: 2);

        // txt MLP
        DiffusionOps.AdaLNModulate(ws.NormedTxt.AsSpan(0, nTxt * d), txt, txtMod.AsSpan(3 * d, d), txtMod.AsSpan(4 * d, d), nTxt, d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);
        GeluMlpDirect($"{pi}.txt_mlp", ws.NormedTxt.AsSpan(0, nTxt * d), nTxt, d, ws.MlpBuf, ws.OutTxt.AsSpan(0, nTxt * d));
        ScaleGateAdd(txt, ws.OutTxt, txtMod, nTxt, d, gateIdx: 5);

        // Project + residual for img (tokens nTxt..nSeq)
        LinearBias($"{pi}.img_attn.proj", ws.AttnOut.AsSpan(nTxt * d, nImg * d), nImg, d, d, ws.OutImg.AsSpan(0, nImg * d));
        ScaleGateAdd(img, ws.OutImg, imgMod, nImg, d, gateIdx: 2);

        // img MLP
        DiffusionOps.AdaLNModulate(ws.NormedImg.AsSpan(0, nImg * d), img, imgMod.AsSpan(3 * d, d), imgMod.AsSpan(4 * d, d), nImg, d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);
        GeluMlpDirect($"{pi}.img_mlp", ws.NormedImg.AsSpan(0, nImg * d), nImg, d, ws.MlpBuf, ws.OutImg.AsSpan(0, nImg * d));
        ScaleGateAdd(img, ws.OutImg, imgMod, nImg, d, gateIdx: 5);
    }

    // ── Single stream block ───────────────────────────────────────────────

    private void SingleBlock(int idx, float[] x, float[] vec,
                              float[] ropeC, float[] ropeS, int nSeq, int nTxt, int nImg,
                              Workspace ws)
    {
        int d  = _p.HiddenSize;
        int nh = _p.NumHeads;
        int hd = _p.HeadDim;
        string p = $"single_blocks.{idx}";

        // Shift, scale and gate
        float[] mod = Modulation($"{p}.modulation.lin", _p.SingleModulation(idx), vec, d, 3);

        // Modulate directly into ws.AttnOut
        DiffusionOps.AdaLNModulate(ws.AttnOut.AsSpan(0, nSeq * d), x, mod.AsSpan(0, d), mod.AsSpan(d, d), nSeq, d, isRmsNorm: !s_fluxLayerNorm, eps: 1e-6f);

        // Fused linear1 into ws.Lin1 [nSeq, 7d]
        MatQ(ws.AttnOut.AsSpan(0, nSeq * d), nSeq, d, $"{p}.linear1.weight", d * 7, OptW($"{p}.linear1.bias"), ws.Lin1.AsSpan(0, nSeq * d * 7));

        // Unpack lin1 into Q, K, V and the MLP portion of Combined
        UnpackSingleLin1(ws.Lin1, ws.Q, ws.K, ws.V, ws.Combined, nSeq, d);

        // QK norm (per-head)
        QKNorm($"{p}.norm", ws.Q, ws.K, 0, nSeq, nh, hd);

        // 2D RoPE on full sequence [txt (identity), img (spatial)]
        Flux2DRoPE.ApplyInPlace(ws.Q, ropeC, ropeS, nSeq, nh, hd);
        Flux2DRoPE.ApplyInPlace(ws.K, ropeC, ropeS, nSeq, nh, hd);

        // Self-attention directly into the first part of ws.Combined [0..nSeq*d]
        DiffusionOps.MultiHeadAttention(ws.Q, ws.K, ws.V, ws.Combined.AsSpan(0, nSeq * d), nSeq, nSeq, nh, hd);

        // GELU on the MLP portion of ws.Combined [nSeq*d .. nSeq*5d]
        DiffusionOps.GeluInPlace(ws.Combined.AsSpan(nSeq * d, nSeq * d * 4));

        // Real bug found 2026-09-11 (FLUX tiling-artifact investigation, docs/056): ws.Combined at
        // this point holds two WHOLE-SEQUENCE blocks back to back -- attn output for every token at
        // [0, nSeq*d), then the GELU'd MLP hidden state for every token at [nSeq*d, nSeq*5d). But
        // the real reference (`FluxSingleTransformerBlock.forward`, `transformer_flux.py`:
        // `torch.cat([attn_output, mlp_hidden_states], dim=2)`, a per-token FEATURE-axis concat)
        // expects `linear2`'s input row i to be `[attn_token_i(d) ++ mlp_token_i(4d)]` -- a genuinely
        // interleaved-per-token layout, not two separate blocks. Reading the whole-block buffer as
        // `[nSeq, 5d]` rows (as the old code did directly) pulls in other tokens' attention output
        // and a misaligned slice of MLP output for every row past the first, corrupting `linear2`'s
        // input on every single block, every token, every forward call. Fixed by re-interleaving
        // into `ws.Lin1` (already stale at this point -- its data was fully consumed by
        // UnpackSingleLin1 above -- reused here as scratch, no new allocation) before `linear2`.
        DiffusionParallel.For(0, nSeq, i =>
        {
            ws.Combined.AsSpan(i * d, d).CopyTo(ws.Lin1.AsSpan(i * d * 5, d));
            ws.Combined.AsSpan(nSeq * d + i * d * 4, d * 4).CopyTo(ws.Lin1.AsSpan(i * d * 5 + d, d * 4));
        });

        // linear2 from the correctly per-token-interleaved [nSeq, 5d] buffer into ws.AttnOut [nSeq, d]
        MatQ(ws.Lin1.AsSpan(0, nSeq * d * 5), nSeq, d * 5, $"{p}.linear2.weight", d, OptW($"{p}.linear2.bias"), ws.AttnOut.AsSpan(0, nSeq * d));

        // Gate and residual
        ScaleGateAdd(x, ws.AttnOut, mod, nSeq, d, gateIdx: 2);
    }

    // Affine-free LayerNorm (BFL's norm_final and the AdaLN pre-norms; sd.cpp ggml_norm) is the default. STINGRAY_FLUX_RMSNORM=1
    // restores the old RMSNorm for comparison. Measured 2026-11-30 (schnell, one step, same noise, against sd.cpp's latent):
    // cosine 0.967 with RMSNorm and the qkv/linear biases restored, 0.992 with LayerNorm. Before the bias fix, RMSNorm looked closer
    // only because the missing biases were being offset by it.
    private static readonly bool s_fluxLayerNorm = Environment.GetEnvironmentVariable("STINGRAY_FLUX_RMSNORM") != "1";
    private static readonly bool s_fluxLayerNormFinal = Environment.GetEnvironmentVariable("STINGRAY_FLUX_RMSNORM") != "1";

    // ── Final layer ───────────────────────────────────────────────────────

    private float[] FinalLayer(float[] img, float[] vec, int nImg, Workspace ws)
    {
        int d = _p.HiddenSize;
        string p = "final_layer";

        // adaLN modulation: shift + scale. The reference's norm_final is an affine-free LayerNorm; see s_fluxLayerNorm.
        var mod = Modulation($"{p}.adaLN_modulation.1", _p.FinalModulation, vec, d, 2);
        DiffusionOps.AdaLNModulate(ws.NormedImg.AsSpan(0, nImg * d), img, mod.AsSpan(0, d), mod.AsSpan(d, d), nImg, d, isRmsNorm: !s_fluxLayerNormFinal, eps: 1e-6f);

        // Linear(d, outChannels)
        return MatQ(ws.NormedImg, nImg, d, $"{p}.linear.weight", _p.OutChannels, W($"{p}.linear.bias"));
    }

    // ── Attention helpers ─────────────────────────────────────────────────

    private void QKNorm(string normPath, float[] q, float[] k, int tokenStart, int tokenCount, int nh, int hd)
    {
        var qScale = W($"{normPath}.query_norm.scale");
        var kScale = W($"{normPath}.key_norm.scale");
        // Norm each head's q and k independently in parallel
        DiffusionParallel.For(0, tokenCount * nh, idx =>
        {
            int t = idx / nh;
            int h = idx % nh;
            int globalToken = tokenStart + t;
            int off = (globalToken * nh + h) * hd;
            DiffusionOps.RmsNorm(q.AsSpan(off, hd), qScale, hd, _p.QkNormEps);
            DiffusionOps.RmsNorm(k.AsSpan(off, hd), kScale, hd, _p.QkNormEps);
        });
    }

    private static void UnpackQkv(float[] qkv, float[] q, float[] k, float[] v, int dstTokenStart, int tokenCount, int d)
    {
        DiffusionParallel.For(0, tokenCount, i =>
        {
            int srcOff = i * d * 3;
            int dstOff = (dstTokenStart + i) * d;
            qkv.AsSpan(srcOff, d).CopyTo(q.AsSpan(dstOff, d));
            qkv.AsSpan(srcOff + d, d).CopyTo(k.AsSpan(dstOff, d));
            qkv.AsSpan(srcOff + d * 2, d).CopyTo(v.AsSpan(dstOff, d));
        });
    }

    private static void UnpackSingleLin1(float[] lin1, float[] q, float[] k, float[] v, float[] combined, int nSeq, int d)
    {
        DiffusionParallel.For(0, nSeq, i =>
        {
            int srcOff = i * d * 7;
            int dstDOff = i * d;
            int dstMlpOff = nSeq * d + i * d * 4;
            lin1.AsSpan(srcOff, d).CopyTo(q.AsSpan(dstDOff, d));
            lin1.AsSpan(srcOff + d, d).CopyTo(k.AsSpan(dstDOff, d));
            lin1.AsSpan(srcOff + d * 2, d).CopyTo(v.AsSpan(dstDOff, d));
            lin1.AsSpan(srcOff + d * 3, d * 4).CopyTo(combined.AsSpan(dstMlpOff, d * 4));
        });
    }

    // ── MLP helpers ───────────────────────────────────────────────────────

    private void GeluMlpDirect(string prefix, ReadOnlySpan<float> x, int n, int d, float[] mlpBuf, Span<float> dst)
    {
        int hidden = d * 4;
        MatQ(x, n, d, $"{prefix}.0.weight", hidden, W($"{prefix}.0.bias"), mlpBuf.AsSpan(0, n * hidden));
        DiffusionOps.GeluInPlace(mlpBuf.AsSpan(0, n * hidden));
        MatQ(mlpBuf.AsSpan(0, n * hidden), n, hidden, $"{prefix}.2.weight", d, W($"{prefix}.2.bias"), dst);
    }

    private float[] MlpProj(string prefix, float[] x, int inDim, int outDim)
    {
        var h = DiffusionOps.Linear(x, W($"{prefix}.in_layer.weight"), W($"{prefix}.in_layer.bias"), 1, inDim, outDim);
        DiffusionOps.SiluInPlace(h);
        return DiffusionOps.Linear(h, W($"{prefix}.out_layer.weight"), W($"{prefix}.out_layer.bias"), 1, outDim, outDim);
    }

    // ── adaLN helpers ─────────────────────────────────────────────────────

    /// <param name="row">Where a model with a table (<paramref name="vec"/> is that table then) keeps them.</param>
    private float[] Modulation(string linPath, int row, float[] vec, int d, int nOut)
    {
        if (_p.HasModulationTable) return vec.AsSpan(row * d, nOut * d).ToArray();

        // Real FLUX (AdaLayerNormZero/AdaLayerNormZeroSingle.forward,
        // diffusers/models/normalization.py): `emb = self.linear(self.silu(emb))` -- SiLU gates
        // the shared conditioning vector BEFORE the modulation linear projects it into the
        // shift/scale/gate chunks. This previously applied SiLU AFTER the linear instead, directly
        // squashing the projected shift/scale/gate values through a nonlinearity they were never
        // meant to pass through -- wrong on every one of the ~4 modulation calls per block, across
        // all 19 double + 38 single blocks. `vec` is reused across multiple Modulation calls (e.g.
        // DoubleBlock's img_mod and txt_mod both read the same vec), so SiLU must run on a COPY,
        // not in place.
        var gated = (float[])vec.Clone();
        DiffusionOps.SiluInPlace(gated);
        return DiffusionOps.Linear(gated, W($"{linPath}.weight"), W($"{linPath}.bias"), 1, d, nOut * d);
    }

    private static unsafe void ScaleGateAdd(float[] x, float[] update, float[] mod,
                                             int n, int d, int gateIdx)
    {
        int gateOff = gateIdx * d;
        fixed (float* pX = x, pU = update, pMod = mod)
        {
            float* pXLocal = pX;
            float* pULocal = pU;
            float* pGate = pMod + gateOff;
            DiffusionParallel.For(0, n, i =>
            {
                int off = i * d;
                var xSpan = new Span<float>(pXLocal + off, d);
                var uSpan = new ReadOnlySpan<float>(pULocal + off, d);
                var gSpan = new ReadOnlySpan<float>(pGate, d);
                TensorPrimitives.MultiplyAdd(uSpan, gSpan, xSpan, xSpan);
            });
        }
    }

    private void LinearNoBias(string path, ReadOnlySpan<float> x, int n, int inDim, int outDim, Span<float> dst)
        => MatQ(x, n, inDim, $"{path}.weight", outDim, null, dst);

    private void LinearBias(string path, ReadOnlySpan<float> x, int n, int inDim, int outDim, Span<float> dst)
        => MatQ(x, n, inDim, $"{path}.weight", outDim, OptW($"{path}.bias"), dst);

    private float[] LinearBias(string path, ReadOnlySpan<float> x, int n, int inDim, int outDim)
    {
        var result = new float[n * outDim];
        LinearBias(path, x, n, inDim, outDim, result.AsSpan());
        return result;
    }

    // ── Timestep sinusoidal embedding ─────────────────────────────────────

    internal static float[] TimestepEmbedding(float t, int dim)
    {
        // Standard sinusoidal embedding at fractional timestep t ∈ [0,1]
        var emb = new float[dim];
        int halfDim = dim / 2;
        float logMax = MathF.Log(10000f);
        for (int i = 0; i < halfDim; i++)
        {
            // Real bug found 2026-09-11 (FLUX tiling-artifact investigation, docs/056 Round 7):
            // real diffusers' get_timestep_embedding (embeddings.py), as FLUX actually configures
            // it (Timesteps(num_channels=256, downscale_freq_shift=0)), divides by `half_dim`
            // (i.e. `half_dim - downscale_freq_shift` with shift=0), not `half_dim - 1`. This
            // perturbs every element of the timestep/guidance sinusoidal embedding uniformly on
            // every denoising step -- real, but a uniform conditioning-vector error, not a
            // spatially-patterned one, so it does not explain the separate remaining tiling
            // artifact (still open, see docs/056).
            float freq = MathF.Exp(-logMax * i / halfDim);
            float v = t * 1000f * freq;   // scale t to [0, 1000]
            emb[i]           = MathF.Cos(v);
            emb[i + halfDim] = MathF.Sin(v);
        }
        return emb;
    }

    // ── Weights and products ──────────────────────────────────────────────

    private float[] W(string name) => _reader.Get(name);

    private float[]? OptW(string name) => _reader.TryGet(name);

    /// <summary>
    /// <paramref name="x"/> [n, inDim] times the matrix <paramref name="wName"/> [outDim, inDim], with the inputs as they are. Rounding them to 8 bits, as the repacked Q4_K
    /// product does, was about 11 s quicker for a step at 512x512 and moved its result by 9% (schnell Q4_K_S, 2026-12-25).
    /// </summary>
    private void MatQ(ReadOnlySpan<float> x, int n, int inDim, string wName, int outDim, float[]? bias, Span<float> result) =>
        _linear.Linear(wName, x[..(n * inDim)], bias, result, n, inDim, outDim);

    private float[] MatQ(float[] x, int n, int inDim, string wName, int outDim, float[]? bias)
    {
        var result = new float[n * outDim];
        MatQ(x.AsSpan(0, n * inDim), n, inDim, wName, outDim, bias, result.AsSpan());
        return result;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _reader.Clear();
            if (_gpuWeightsResident is not null)
            {
                _gpuWeightsResident.Dispose();
                _gpuWeightsResident = null;
            }
            if (_cachedTxtGpu is not null)
            {
                _backend!.Free(_cachedTxtGpu);
                _cachedTxtGpu = null;
            }
            _cachedPooledEmbed = null;
            _cachedVProj = null;
            _cachedGuidance = null;
            _cachedGProj = null;
            _cachedTxtEmbeds = null;
            _cachedTxtHidden = null;
            _cachedAllIds = null;
            _cachedAllRope = null;
            _linear.Dispose();
            _weights.Dispose();
        }
    }
}
