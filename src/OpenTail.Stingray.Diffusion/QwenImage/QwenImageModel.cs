using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.QwenImage;

/// <summary>
/// Native C# Qwen Image 60-layer MM-DiT diffusion transformer model.
/// Supports standard Text-to-Image and Qwen Image Edit (reference visual conditioning).
/// Reference: stable-diffusion.cpp:src/model/diffusion/qwen_image.hpp:QwenImageModel
/// </summary>
public sealed class QwenImageModel : IDisposable
{
    private readonly IWeightLoader _weights;
    private readonly QwenImageParams _shape;
    private readonly string _prefix;
    private readonly IComputeBackend? _backend;
    private readonly Dictionary<string, CoreTensor>? _gpuWeights;
    private readonly int _numLayers;
    private readonly QuantizedWeightCache _cache;
    private bool _gpuDisabled;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, float[]?> _biasCache = new(StringComparer.Ordinal);
    private bool _disposed;
    private QwenImageGpuWeights? _residentGpuWeights;
    private QwenImageGpuWorkspace? _residentGpuWorkspace;

    // Per-block diagnostic hooks (docs/094 Phase 2's GPU-bug bisection, 2026-09-20), same
    // convention already proven in WanModel (OnBlockOutputCpu/OnBlockOutputGpu) -- lets a real test
    // dump the [img] hidden state after each of the 60 blocks on both paths and diff them to find
    // the FIRST divergence point, rather than guessing at op-level candidates (8 already ruled out
    // that way for this exact bug, see docs/094).
    public Action<int, float[]>? OnBlockOutputCpu { get; set; }
    public Action<int, float[]>? OnBlockOutputGpu { get; set; }

    /// <summary>Same event as <see cref="OnBlockOutputCpu"/> but also exposes the [txt] stream's
    /// post-block state (docs/094 Phase 2 follow-up, 2026-09-20) -- needed to freeze a real
    /// mid-trajectory (img, txt) pair as the common input for a single-block cross-injection
    /// experiment (<see cref="RunSingleBlockGpuForTest"/>/<see cref="RunSingleBlockCpuForTest"/>),
    /// since Qwen Image's joint attention consumes both streams and the older img-only hook can't
    /// reproduce a real block's actual input.</summary>
    public Action<int, float[], float[]>? OnBlockStateCpu { get; set; }

    // RoPE cache (docs/094 FLUX.2 GPU optimization wave's cross-model caching survey, 2026-09-20):
    // Compute3DRoPE depends only on (numTxtTokens, patchH, patchW, HeadDim) -- fixed for the whole
    // generation -- but both Forward() and ForwardGpu() recomputed it via fresh trig evaluation on
    // every single denoising step. Same bug class already found and fixed in Flux2DiT/WanModel/
    // HunyuanVideoModel this same pass. Shared by both CPU and GPU paths since the math (and the
    // key it depends on) is identical either way.
    private readonly object _ropeCacheLock = new();
    private string? _cachedRopeKey;
    private (float[] cos, float[] sin)? _cachedRope;
    private float[]? _residentRope;

    private (float[] cos, float[] sin) GetOrComputeRope(int numTxtTokens, int patchH, int patchW, IReadOnlyList<GivenPicture>? given = null)
    {
        string key = $"{numTxtTokens}:{patchH}x{patchW}{string.Concat((given ?? []).Select(g => $",{g.H}x{g.W}"))}";
        lock (_ropeCacheLock)
        {
            if (_cachedRopeKey == key && _cachedRope is not null) return _cachedRope.Value;
            var rope = _shape.IsMageFlow
                ? QwenImageRoPE.ComputeMageFlow(numTxtTokens, [(patchH, patchW), .. (given ?? []).Select(g => (g.H, g.W))])
                : QwenImageRoPE.Compute3DRoPE(numTxtTokens, patchH, patchW, HeadDim);
            _cachedRopeKey = key;
            _cachedRope = rope;
            return rope;
        }
    }

    /// <summary>A given picture's latent [channels, H, W], for Mage-Flow's editing model.</summary>
    public readonly record struct GivenPicture(float[] Latent, int H, int W);

    public const int HiddenDim = 3072;
    public const int NumHeads = 24;
    public const int HeadDim = 128;

    // Qwen-Image's own sizes. The network itself goes by its QwenImageParams.
    public const int PatchSize = 2;
    public const int InChannels = 64;   // 16 * 2 * 2
    public const int OutChannels = 16;
    public const int ContextDim = 3584; // Qwen2.5-VL text dimension

    public int NumLayers => _numLayers;

    public QwenImageModel(IWeightLoader weights, string prefix = "", int numLayers = 60, IComputeBackend? backend = null, QwenImageParams? shape = null)
    {
        _weights = weights;
        _shape = shape ?? QwenImageParams.QwenImage;
        _prefix = prefix;
        _backend = backend;
        // Budget 0: no unpacked or repacked copy of any matrix is kept.
        _cache = new QuantizedWeightCache(weights, budgetBytes: 0);
        _numLayers = DetectNumLayers(weights, prefix, numLayers);
        if (backend is not null)
            _gpuWeights = new Dictionary<string, CoreTensor>(StringComparer.Ordinal);
    }

    private static int DetectNumLayers(IWeightLoader weights, string prefix, int fallback)
    {
        for (int i = 80; i >= 0; i--)
        {
            string key = $"{prefix}transformer_blocks.{i}.attn.to_q.weight";
            if (weights.Contains(key) || weights.Contains("model.diffusion_model." + key))
                return i + 1;
        }
        return fallback;
    }

    private string Resolve(string name)
    {
        string direct = _prefix + name;
        if (_weights.Contains(direct)) return direct;
        if (_weights.Contains("model.diffusion_model." + direct)) return "model.diffusion_model." + direct;
        if (_weights.Contains("transformer." + direct)) return "transformer." + direct;
        return direct;
    }

    // NOT cached, deliberately -- a single 60-layer Forward() pass touches every distinct
    // per-block tensor exactly once (no reuse WITHIN one pass), so a permanent Dictionary cache
    // gives zero benefit inside a single call and only pays off across the ~steps calls in one
    // generation, at the cost of holding every dequantized layer in memory simultaneously forever.
    // At Q3_K_S (real checkpoint) that's roughly a 9x dequant-to-float32 expansion across 60
    // layers -- measured growing linearly to 53GB+ and still climbing (heading toward ~75GB) on
    // this 64GB machine before being killed for OOM, real run, 2026-09-18 (see docs/086). Re-reading
    // fresh per call costs at most `steps` extra dequant passes over the same 8.3GB compressed
    // checkpoint -- cheap relative to risking an OOM kill. Small per-head norm weights ([128]/
    // [3072]) are negligible either way; this only matters for the large per-layer matmul weights.
    private float[] GetWeight(string name)
    {
        string fullName = Resolve(name);
        return _weights.ReadF32(fullName);
    }

    /// <summary>
    /// <c>txt_norm</c>: RMSNorm (eps 1e-6) over the Qwen2.5-VL conditioning before <c>txt_in</c> -- stable-diffusion.cpp
    /// <c>qwen_image.hpp forward_orig</c> and diffusers' <c>QwenImageTransformer2DModel</c>. Missing from both paths
    /// until 2026-09-27: one-step velocity sat ~2x further from sd.cpp than sd.cpp's own CPU and Vulkan backends are
    /// from each other (docs/102 #13).
    /// </summary>
    private float[] TxtNorm(float[] textContext)
    {
        _txtNormWeight ??= TryGetWeight("txt_norm.weight") ?? [];
        if (_txtNormWeight.Length != _shape.ContextDim) return textContext;
        var normed = (float[])textContext.Clone();
        DiffusionOps.RmsNorm(normed, _txtNormWeight, _shape.ContextDim, 1e-6f);
        return normed;
    }

    private float[]? _txtNormWeight;

    private float[]? TryGetWeight(string name)
    {
        string fullName = Resolve(name);
        if (_weights.Contains(fullName))
        {
            return _weights.ReadF32(fullName);
        }
        return null;
    }

    private void EnsureGpuResident(int numImgTokens, int numTxtTokens, float[] ropeCos, float[] ropeSin)
    {
        // Workspace first so the weight upload (which fills the heap as far as it goes) can't
        // starve it.
        // The workspace holds the position table: a portrait and a landscape picture can have equally many tokens but not the same positions.
        if (_residentGpuWorkspace is null
            || !ReferenceEquals(_residentRope, ropeCos)
            || _residentGpuWorkspace.NumImgTokens != numImgTokens
            || _residentGpuWorkspace.NumTxtTokens != numTxtTokens)
        {
            _residentGpuWorkspace?.Dispose();
            QwenImageProfile.WorkspaceCreations++;
            _residentRope = ropeCos;
            _residentGpuWorkspace = new QwenImageGpuWorkspace(_backend!, numImgTokens, numTxtTokens, _shape.HiddenDim, _shape.InChannels, ropeCos, ropeSin, HeadDim);
        }

        if (_residentGpuWeights is null)
        {
            int? cap = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_QWEN_GPU_BLOCKS"), out int c) ? c : null;
            _residentGpuWeights = new QwenImageGpuWeights(_backend!, new QwenImageFile(_weights, Resolve), _numLayers, _shape.HiddenDim, _shape.InChannels, HeadDim, cap);
            if (_residentGpuWeights.ResidentBlockCount < _numLayers)
                Console.WriteLine($"[QwenImage] {_residentGpuWeights.ResidentBlockCount} of {_numLayers} blocks fit on the device; the rest run on the processor.");
        }
    }

    /// <summary>
    /// GPU-resident forward pass (docs/094 Phase 2). Standard text-to-image only (no Edit
    /// reference-latent conditioning -- see <see cref="Forward"/>'s dispatch guard). Mirrors the CPU
    /// <see cref="Forward"/>/<see cref="TransformerBlock"/>/<see cref="JointAttention"/> structure
    /// block-for-block; every op maps to an existing Vulkan primitive already proven correct by
    /// FLUX.1/FLUX.2/SD3.5's own GPU ports (<see cref="QwenImageGpuWeights"/>'s doc comment has the
    /// full architectural-difference rationale for why each substitution is safe).
    /// </summary>
    private float[] ForwardGpu(
        IVisionOpsBackend visionOps,
        IImageOpsBackend imageOps,
        float[] latent, float timestep, float[] textContext, int latH, int latW, IReadOnlyList<GivenPicture>? given)
    {
        int patchH = latH / _shape.PatchSize;
        int patchW = latW / _shape.PatchSize;
        var packedInput = PackAll(latent, latH, latW, given);
        int numTargetTokens = patchH * patchW, numImgTokens = packedInput.Length / _shape.InChannels;
        int numTxtTokens = textContext.Length / _shape.ContextDim;
        int totalTokens = numTxtTokens + numImgTokens;

        var swStage = System.Diagnostics.Stopwatch.StartNew();
        int wsCreationsBefore = QwenImageProfile.WorkspaceCreations;
        var (ropeCos, ropeSin) = GetOrComputeRope(numTxtTokens, patchH, patchW, given);
        long msRope = swStage.ElapsedMilliseconds;
        EnsureGpuResident(numImgTokens, numTxtTokens, ropeCos, ropeSin);
        long msEnsure = swStage.ElapsedMilliseconds - msRope;
        var gw = _residentGpuWeights!;
        var ws = _residentGpuWorkspace!;

        swStage.Restart();
        // Input projections (host-side patchify, then a real GEMM upload each -- same pattern
        // MMDiTModel.ForwardGpu uses for its own x_embedder).
        var imgTokensF32 = Linear("img_in", packedInput, _shape.InChannels, _shape.HiddenDim);
        var txtTokensF32 = Linear("txt_in", TxtNorm(textContext), _shape.ContextDim, _shape.HiddenDim);
        var xGpu = _backend!.Upload(imgTokensF32.AsSpan(0, numImgTokens * _shape.HiddenDim), TensorShape.D2(numImgTokens, _shape.HiddenDim), exact: true);
        var cGpu = _backend.Upload(txtTokensF32.AsSpan(0, numTxtTokens * _shape.HiddenDim), TensorShape.D2(numTxtTokens, _shape.HiddenDim), exact: true);

        // Timestep embedding: tiny (256->3072->3072), kept on the existing CPU path (same choice
        // MMDiTModel.ForwardGpu makes for its own time+pooled embedding).
        var tEmb = ComputeTimestepEmbedding(timestep);
        var tVecSilu = DiffusionOpsSilu(tEmb);
        var tVecGpu = _backend.Upload(tVecSilu.AsSpan(0, _shape.HiddenDim), TensorShape.D1(_shape.HiddenDim), exact: true);

        long msInputs = swStage.ElapsedMilliseconds;
        swStage.Restart();
        bool batchSuccess = false;
        try
        {
            // Per-block batching (docs/094 Phase 2 debugging pass, 2026-09-19), NOT one single
            // 60-layer batch: real precedent in this codebase for a single giant batch being a
            // genuine bug/regression source (FLUX.2's Stage 5 finding -- see
            // docs/4-performance/diffusion/093-flux2-gpu-performance-optimization-plan.md). Being investigated as a
            // candidate for this port's own "runs fine, wrong texture" defect.
            int gpuBlocks = gw.ResidentBlockCount;
            for (int b = 0; b < gpuBlocks; b++)
            {
                imageOps.BeginBatch();
                RunBlockGpu(visionOps, imageOps, ws, gw.Block(b), xGpu, cGpu, tVecGpu, numImgTokens, numTxtTokens, totalTokens);
                imageOps.EndBatch();

                if (OnBlockOutputGpu != null)
                {
                    var imgHost = new float[numImgTokens * _shape.HiddenDim];
                    _backend.Download(xGpu, imgHost);
                    OnBlockOutputGpu(b, imgHost);
                }
            }
            batchSuccess = true;

            if (gpuBlocks < _numLayers)
            {
                // Hybrid tail: the blocks that didn't fit on the GPU run on the verified CPU path,
                // continuing from the GPU residual streams.
                var img = new float[numImgTokens * _shape.HiddenDim];
                var txt = new float[numTxtTokens * _shape.HiddenDim];
                _backend.Download(xGpu, img);
                _backend.Download(cGpu, txt);
                for (int b = gpuBlocks; b < _numLayers; b++)
                {
                    (img, txt) = TransformerBlock($"transformer_blocks.{b}", img, txt, tEmb, ropeCos, ropeSin, numImgTokens, numTxtTokens, modulateIndex: null);
                    OnBlockOutputCpu?.Invoke(b, img);
                }
                return FinalLayerCpu(img, tEmb, numTargetTokens, latH, latW);
            }

            long msBlocks = swStage.ElapsedMilliseconds;
            swStage.Restart();
            // Final layer: norm_out.linear (AdaLN shift/scale) + proj_out.
            imageOps.BeginBatch();
            visionOps.Sgemm(ws.FinalMod, tVecGpu, gw.FinalNormLinearWeight, 1, _shape.HiddenDim, 2 * _shape.HiddenDim);
            if (gw.FinalNormLinearBias is { } fnb) imageOps.AddRowBroadcastInPlace(ws.FinalMod, fnb, 1, 2 * _shape.HiddenDim);

            visionOps.AdaLNModulate(ws.NormedImg1, xGpu, ws.FinalMod, numTargetTokens, _shape.HiddenDim, shiftOffset: _shape.HiddenDim, scaleOffset: 0, isRmsNorm: false, eps: 1e-6f);

            visionOps.Sgemm(ws.Unpatchified, ws.NormedImg1, gw.FinalProjOutWeight, numTargetTokens, _shape.HiddenDim, _shape.InChannels);
            if (gw.FinalProjOutBias is { } fpb) imageOps.AddRowBroadcastInPlace(ws.Unpatchified, fpb, numTargetTokens, _shape.InChannels);
            imageOps.EndBatch();

            var outPacked = new float[numTargetTokens * _shape.InChannels];
            _backend.Download(ws.Unpatchified, outPacked);
            QwenImageProfile.Log(
                $"forward img={numImgTokens} txt={numTxtTokens} tokens: rope {msRope} ms, ensure-resident {msEnsure} ms " +
                $"(workspace creations this call: {QwenImageProfile.WorkspaceCreations - wsCreationsBefore}), inputs {msInputs} ms, " +
                $"{gpuBlocks} blocks {msBlocks} ms ({(gpuBlocks > 0 ? msBlocks / (double)gpuBlocks : 0):F0} ms/block), final+readback {swStage.ElapsedMilliseconds} ms");
            if (QwenImageProfile.OpsEnabled) QwenImageProfile.Log("block groups (sum over blocks, perturbed by extra syncs): " + QwenImageProfile.TakeGroupSummary());
            return Unpack(outPacked, latH, latW);
        }
        finally
        {
            if (!batchSuccess)
            {
                try { imageOps.EndBatch(); } catch { }
            }
            _backend.Free(tVecGpu);
            _backend.Free(xGpu);
            _backend.Free(cGpu);
        }
    }

    /// <summary>
    /// One MM-DiT block's GPU compute, extracted verbatim from <see cref="ForwardGpu"/>'s per-block
    /// loop body (docs/094 Phase 2 follow-up, 2026-09-20) so the production 60-block loop and a
    /// single-block isolation test (<see cref="RunSingleBlockGpuForTest"/>) share the exact same
    /// code path -- no risk of the two drifting apart. Mutates <paramref name="xGpu"/>/
    /// <paramref name="cGpu"/> in place (the real residual streams), matching the loop's own
    /// behavior. Caller owns BeginBatch/EndBatch.
    /// </summary>
    private void RunBlockGpu(
        IVisionOpsBackend visionOps, IImageOpsBackend imageOps,
        QwenImageGpuWorkspace ws, QwenImageGpuWeights.BlockGpuWeights bw,
        CoreTensor xGpu, CoreTensor cGpu, CoreTensor tVecGpu,
        int numImgTokens, int numTxtTokens, int totalTokens)
    {
        QwenImageProfile.StartBlock();
        visionOps.Sgemm(ws.ImgMod, tVecGpu, bw.ImgModWeight, 1, _shape.HiddenDim, 6 * _shape.HiddenDim);
        if (bw.ImgModBias is { } imb) imageOps.AddRowBroadcastInPlace(ws.ImgMod, imb, 1, 6 * _shape.HiddenDim);
        visionOps.Sgemm(ws.TxtMod, tVecGpu, bw.TxtModWeight, 1, _shape.HiddenDim, 6 * _shape.HiddenDim);
        if (bw.TxtModBias is { } tmb) imageOps.AddRowBroadcastInPlace(ws.TxtMod, tmb, 1, 6 * _shape.HiddenDim);
        QwenImageProfile.Checkpoint(imageOps, 0);

        // Affine-free LayerNorm + modulate (isRmsNorm: false -- see QwenImageModel's own
        // CPU doc comment on LayerNormNoAffine; AdaLNModulate with isRmsNorm:false applies
        // the equivalent plain-LayerNorm-then-(1+scale)*x+shift used elsewhere for SD3.5).
        visionOps.AdaLNModulate(ws.NormedImg1, xGpu, ws.ImgMod, numImgTokens, _shape.HiddenDim, shiftOffset: 0, scaleOffset: _shape.HiddenDim, isRmsNorm: false, eps: 1e-6f);
        visionOps.AdaLNModulate(ws.NormedTxt1, cGpu, ws.TxtMod, numTxtTokens, _shape.HiddenDim, shiftOffset: 0, scaleOffset: _shape.HiddenDim, isRmsNorm: false, eps: 1e-6f);

        // Separate (non-fused) Q/K/V projections.
        visionOps.Sgemm(ws.ImgQ, ws.NormedImg1, bw.ImgToQWeight, numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.ImgToQBias is { } imgQ) imageOps.AddRowBroadcastInPlace(ws.ImgQ, imgQ, numImgTokens, _shape.HiddenDim);
        visionOps.Sgemm(ws.ImgK, ws.NormedImg1, bw.ImgToKWeight, numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.ImgToKBias is { } imgK) imageOps.AddRowBroadcastInPlace(ws.ImgK, imgK, numImgTokens, _shape.HiddenDim);
        visionOps.Sgemm(ws.ImgV, ws.NormedImg1, bw.ImgToVWeight, numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.ImgToVBias is { } imgV) imageOps.AddRowBroadcastInPlace(ws.ImgV, imgV, numImgTokens, _shape.HiddenDim);
        visionOps.Sgemm(ws.TxtQ, ws.NormedTxt1, bw.TxtAddQWeight, numTxtTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.TxtAddQBias is { } txtQ) imageOps.AddRowBroadcastInPlace(ws.TxtQ, txtQ, numTxtTokens, _shape.HiddenDim);
        visionOps.Sgemm(ws.TxtK, ws.NormedTxt1, bw.TxtAddKWeight, numTxtTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.TxtAddKBias is { } txtK) imageOps.AddRowBroadcastInPlace(ws.TxtK, txtK, numTxtTokens, _shape.HiddenDim);
        visionOps.Sgemm(ws.TxtV, ws.NormedTxt1, bw.TxtAddVWeight, numTxtTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.TxtAddVBias is { } txtV) imageOps.AddRowBroadcastInPlace(ws.TxtV, txtV, numTxtTokens, _shape.HiddenDim);
        QwenImageProfile.Checkpoint(imageOps, 1);

        // Per-stream QK-RMSNorm (different learned scales for img vs. txt).
        visionOps.QKNorm(ws.ImgQ, ws.ImgK, bw.ImgNormQScale, bw.ImgNormKScale, numImgTokens, _shape.Heads, HeadDim, eps: 1e-6f);
        visionOps.QKNorm(ws.TxtQ, ws.TxtK, bw.TxtNormQScale, bw.TxtNormKScale, numTxtTokens, _shape.Heads, HeadDim, eps: 1e-6f);

        // Concatenate [txt; img] (Qwen Image's own ordering -- opposite of FLUX/SD3.5's
        // [img; txt], confirmed against the CPU path's ConcatSequences call order).
        visionOps.FluxConcatTxtImg(ws.TxtQ, ws.ImgQ, ws.Q, numTxtTokens, numImgTokens, _shape.HiddenDim);
        visionOps.FluxConcatTxtImg(ws.TxtK, ws.ImgK, ws.K, numTxtTokens, numImgTokens, _shape.HiddenDim);
        visionOps.FluxConcatTxtImg(ws.TxtV, ws.ImgV, ws.V, numTxtTokens, numImgTokens, _shape.HiddenDim);

        // 3D-RoPE over the full joint sequence at once (matches the CPU path's single
        // ApplyRoPE call over the concatenated q/k arrays).
        visionOps.Flux2DRoPE(ws.Q, ws.K, ws.RopeCos, ws.RopeSin, startToken: 0, tokenCount: totalTokens, _shape.Heads, HeadDim);
        QwenImageProfile.Checkpoint(imageOps, 2);

        imageOps.MultiHeadAttentionTiled(ws.AttnOut, ws.Q, ws.K, ws.V, totalTokens, totalTokens, _shape.Heads, HeadDim);
        QwenImageProfile.Checkpoint(imageOps, 3);

        // Slice the joint attention output back into per-stream buffers ([txt; img] order:
        // txt occupies rows [0, numTxt), img occupies [numTxt, numTxt+numImg)).
        visionOps.FluxSliceImg(ws.AttnOut, ws.TxtAttnOut, nTxt: 0, nImg: numTxtTokens, dim: _shape.HiddenDim);
        visionOps.FluxSliceImg(ws.AttnOut, ws.ImgAttnOut, nTxt: numTxtTokens, nImg: numImgTokens, dim: _shape.HiddenDim);

        visionOps.Sgemm(ws.ImgOut, ws.ImgAttnOut, bw.ImgToOutWeight, numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.ImgToOutBias is { } iob) imageOps.AddRowBroadcastInPlace(ws.ImgOut, iob, numImgTokens, _shape.HiddenDim);
        visionOps.ScaleGateAdd(xGpu, ws.ImgOut, ws.ImgMod, numImgTokens, _shape.HiddenDim, gateOffset: 2 * _shape.HiddenDim);

        visionOps.Sgemm(ws.TxtOut, ws.TxtAttnOut, bw.TxtToAddOutWeight, numTxtTokens, _shape.HiddenDim, _shape.HiddenDim);
        if (bw.TxtToAddOutBias is { } tob) imageOps.AddRowBroadcastInPlace(ws.TxtOut, tob, numTxtTokens, _shape.HiddenDim);
        visionOps.ScaleGateAdd(cGpu, ws.TxtOut, ws.TxtMod, numTxtTokens, _shape.HiddenDim, gateOffset: 2 * _shape.HiddenDim);
        QwenImageProfile.Checkpoint(imageOps, 4);

        // Norm2 + plain-GELU FFN (NOT gated -- see QwenImageGpuWeights' doc comment).
        visionOps.AdaLNModulate(ws.NormedImg2, xGpu, ws.ImgMod, numImgTokens, _shape.HiddenDim, shiftOffset: 3 * _shape.HiddenDim, scaleOffset: 4 * _shape.HiddenDim, isRmsNorm: false, eps: 1e-6f);
        visionOps.AdaLNModulate(ws.NormedTxt2, cGpu, ws.TxtMod, numTxtTokens, _shape.HiddenDim, shiftOffset: 3 * _shape.HiddenDim, scaleOffset: 4 * _shape.HiddenDim, isRmsNorm: false, eps: 1e-6f);

        int ffDim = _shape.HiddenDim * 4;
        if (bw.ImgMlpUpChunks is { } upChunks && bw.ImgMlpDownChunks is { } downChunks)
        {
            // Chunked MLP (docs/4-performance/gpu/vulkan-gemm/vulkan-gemm.md (Part 2), Phase 2c): the 12288-wide hidden
            // activation is kept as four contiguous 3072-wide slices. The quantized GEMM runs a K=12288 product far slower than four
            // K=3072 products over contiguous buffers (measured), so the up projection is computed slice by slice (each slice
            // gets its own bias slice and GELU) and the down projection accumulates the four partial products. Only the order
            // in which the K sum is accumulated differs from the single-GEMM path.
            for (int c = 0; c < upChunks.Length; c++)
            {
                visionOps.Sgemm(ws.ImgMlpChunks[c], ws.NormedImg2, upChunks[c], numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
                if (bw.ImgMlpUpBiasChunks![c] is { } imubc) imageOps.AddRowBroadcastInPlace(ws.ImgMlpChunks[c], imubc, numImgTokens, _shape.HiddenDim);
                visionOps.VisionGeluInPlace(ws.ImgMlpChunks[c]);
            }
            visionOps.Sgemm(ws.ImgOut, ws.ImgMlpChunks[0], downChunks[0], numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
            for (int c = 1; c < downChunks.Length; c++)
            {
                visionOps.Sgemm(ws.ImgMlpPart, ws.ImgMlpChunks[c], downChunks[c], numImgTokens, _shape.HiddenDim, _shape.HiddenDim);
                imageOps.AddScaledInPlace(ws.ImgOut, ws.ImgMlpPart, 1.0f);
            }
        }
        else
        {
            visionOps.Sgemm(ws.ImgMlpBuf, ws.NormedImg2, bw.ImgMlpUpWeight, numImgTokens, _shape.HiddenDim, ffDim);
            if (bw.ImgMlpUpBias is { } imub) imageOps.AddRowBroadcastInPlace(ws.ImgMlpBuf, imub, numImgTokens, ffDim);
            visionOps.VisionGeluInPlace(ws.ImgMlpBuf);
            visionOps.Sgemm(ws.ImgOut, ws.ImgMlpBuf, bw.ImgMlpDownWeight, numImgTokens, ffDim, _shape.HiddenDim);
        }
        if (bw.ImgMlpDownBias is { } imdb) imageOps.AddRowBroadcastInPlace(ws.ImgOut, imdb, numImgTokens, _shape.HiddenDim);
        visionOps.ScaleGateAdd(xGpu, ws.ImgOut, ws.ImgMod, numImgTokens, _shape.HiddenDim, gateOffset: 5 * _shape.HiddenDim);

        visionOps.Sgemm(ws.TxtMlpBuf, ws.NormedTxt2, bw.TxtMlpUpWeight, numTxtTokens, _shape.HiddenDim, ffDim);
        if (bw.TxtMlpUpBias is { } tmub) imageOps.AddRowBroadcastInPlace(ws.TxtMlpBuf, tmub, numTxtTokens, ffDim);
        visionOps.VisionGeluInPlace(ws.TxtMlpBuf);
        visionOps.Sgemm(ws.TxtOut, ws.TxtMlpBuf, bw.TxtMlpDownWeight, numTxtTokens, ffDim, _shape.HiddenDim);
        if (bw.TxtMlpDownBias is { } tmdb) imageOps.AddRowBroadcastInPlace(ws.TxtOut, tmdb, numTxtTokens, _shape.HiddenDim);
        visionOps.ScaleGateAdd(cGpu, ws.TxtOut, ws.TxtMod, numTxtTokens, _shape.HiddenDim, gateOffset: 5 * _shape.HiddenDim);
        QwenImageProfile.Checkpoint(imageOps, 5);
    }

    /// <summary>
    /// Test-only single-block GPU isolation entry point (docs/094 Phase 2 follow-up, 2026-09-20):
    /// runs exactly ONE block (via the shared <see cref="RunBlockGpu"/>) against an arbitrary
    /// injected (img, txt) state -- e.g. a real CPU trajectory's state entering block 29, captured
    /// via <see cref="OnBlockStateCpu"/> -- rather than the block's own accumulated GPU trajectory.
    /// This is the "common-input" cross-injection technique: it isolates ONE block's own numerical
    /// behavior from 28+ blocks of upstream accumulated drift.
    ///
    /// <para><b>Deliberately does NOT call <see cref="EnsureGpuResident"/></b>: that method uploads
    /// ALL 60 blocks' weights (~41GB at FP16 for this ~20.8B-param checkpoint, observed to push this
    /// machine's RAM usage to near-total during a real end-to-end run) even though this test only
    /// ever touches one block. Instead builds a fresh, standalone
    /// <see cref="QwenImageGpuWorkspace"/> and exactly ONE <see cref="QwenImageGpuWeights.BlockGpuWeights"/>
    /// per call, both disposed immediately after -- bounding this test's real footprint to roughly
    /// 680MB (FP16) or 1.36GB (<paramref name="forceFp32ForThisBlock"/>: true), not the whole
    /// model's resident set.</para>
    /// </summary>
    public (float[] imgOut, float[] txtOut) RunSingleBlockGpuForTest(
        int blockIndex, float[] imgIn, float[] txtIn, float timestep,
        int numImgTokens, int numTxtTokens, int patchH, int patchW,
        bool forceFp32ForThisBlock = false)
    {
        if (_backend is not IVisionOpsBackend visionOps || _backend is not IImageOpsBackend imageOps)
            throw new InvalidOperationException("RunSingleBlockGpuForTest requires a GPU backend implementing IVisionOpsBackend/IImageOpsBackend.");

        var (ropeCos, ropeSin) = GetOrComputeRope(numTxtTokens, patchH, patchW);
        using var ws = new QwenImageGpuWorkspace(_backend!, numImgTokens, numTxtTokens, _shape.HiddenDim, _shape.InChannels, ropeCos, ropeSin, HeadDim);
        using var bw = new QwenImageGpuWeights.BlockGpuWeights(_backend!, new QwenImageFile(_weights, Resolve), blockIndex, _shape.HiddenDim, HeadDim, forceFp32ForThisBlock);

        int totalTokens = numImgTokens + numTxtTokens;
        var tEmb = ComputeTimestepEmbedding(timestep);
        var tVecSilu = DiffusionOpsSilu(tEmb);

        var xGpu = _backend!.Upload(imgIn.AsSpan(0, numImgTokens * _shape.HiddenDim), TensorShape.D2(numImgTokens, _shape.HiddenDim), exact: true);
        var cGpu = _backend.Upload(txtIn.AsSpan(0, numTxtTokens * _shape.HiddenDim), TensorShape.D2(numTxtTokens, _shape.HiddenDim), exact: true);
        var tVecGpu = _backend.Upload(tVecSilu.AsSpan(0, _shape.HiddenDim), TensorShape.D1(_shape.HiddenDim), exact: true);

        try
        {
            imageOps.BeginBatch();
            bool ok = false;
            try
            {
                RunBlockGpu(visionOps, imageOps, ws, bw, xGpu, cGpu, tVecGpu, numImgTokens, numTxtTokens, totalTokens);
                ok = true;
            }
            finally
            {
                if (ok) imageOps.EndBatch();
                else { try { imageOps.EndBatch(); } catch { } }
            }

            var imgOut = new float[numImgTokens * _shape.HiddenDim];
            var txtOut = new float[numTxtTokens * _shape.HiddenDim];
            _backend.Download(xGpu, imgOut);
            _backend.Download(cGpu, txtOut);
            return (imgOut, txtOut);
        }
        finally
        {
            _backend.Free(xGpu);
            _backend.Free(cGpu);
            _backend.Free(tVecGpu);
        }
    }

    /// <summary>
    /// Test-only single-block CPU isolation entry point, mirroring
    /// <see cref="RunSingleBlockGpuForTest"/> -- runs exactly one <see cref="TransformerBlock"/>
    /// call against an arbitrary injected (img, txt) state. Used as the CPU-side control/reference
    /// for the same cross-injection experiment.
    ///
    /// <para><b>WARNING, real trap found and fixed 2026-09-20 (docs/094 Phase 2 follow-up)</b>:
    /// <see cref="TransformerBlock"/> mutates <paramref name="imgIn"/>/<paramref name="txtIn"/> IN
    /// PLACE (it applies the residual directly onto the passed arrays and returns those SAME
    /// references) -- calling this method turns your input arrays into the block's OUTPUT as a
    /// side effect. If you need to reuse the same input elsewhere afterward (e.g. also feeding it to
    /// <see cref="RunSingleBlockGpuForTest"/>), pass clones here, not the originals — a real bug in
    /// an earlier version of <c>QwenImageBlock29Fp32IsolationTests</c> called this on the same
    /// arrays it later fed to the GPU lanes, silently corrupting them and producing a large, entirely
    /// spurious CPU-vs-GPU divergence that had nothing to do with the GPU at all.</para>
    /// </summary>
    public (float[] imgOut, float[] txtOut) RunSingleBlockCpuForTest(
        int blockIndex, float[] imgIn, float[] txtIn, float timestep, int patchH, int patchW)
    {
        int numImg = imgIn.Length / _shape.HiddenDim;
        int numTxt = txtIn.Length / _shape.HiddenDim;
        var tEmb = ComputeTimestepEmbedding(timestep);
        var (cos, sin) = GetOrComputeRope(numTxt, patchH, patchW);
        string prefix = $"transformer_blocks.{blockIndex}";
        return TransformerBlock(prefix, imgIn, txtIn, tEmb, cos, sin, numImg, numTxt, modulateIndex: null);
    }

    /// <summary>
    /// Evaluates the Qwen Image transformer forward pass.
    /// Supports optional reference image latents for Qwen Image Edit.
    /// </summary>
    public float[] Forward(
        float[] latent,
        float timestep,
        float[] textContext,
        int latH,
        int latW,
        float[]? refLatent = null,
        IReadOnlyList<GivenPicture>? given = null)
    {
        // GPU-resident path (docs/094 Phase 2) only covers standard text-to-image (no Edit
        // reference-latent conditioning yet, matching the scope of every other GPU port in this
        // codebase's first pass) -- fall back to CPU when refLatent is supplied.
        if (!_gpuDisabled && _backend is not null && refLatent is null && _backend is IVisionOpsBackend visionOps && _backend is IImageOpsBackend imageOps)
        {
            try
            {
                lock (this)
                {
                    return ForwardGpu(visionOps, imageOps, latent, timestep, textContext, latH, latW, given);
                }
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // Fall back to CPU for the rest of this model's lifetime. Retrying every call
                // re-attempted the whole 20B-parameter upload per forward (and on a device that can't
                // hold it -- e.g. a shared-memory iGPU, ErrorOutOfHostMemory -- turned each CPU step
                // from ~34s into ~250s).
                _gpuDisabled = true;
                Console.WriteLine($"[QwenImage] GPU forward failed, using CPU from now on: {ex.GetType().Name}: {ex.Message}");
            }
        }

        int patchH = latH / _shape.PatchSize;
        int patchW = latW / _shape.PatchSize;
        int numTargetTokens = patchH * patchW;
        int numTxtTokens = textContext.Length / _shape.ContextDim;

        // 1. Pack the latent, and any given pictures, into rows
        var packedInput = PackAll(latent, latH, latW, given);
        int[]? modulateIndex = null;
        int numImgTokens = packedInput.Length / _shape.InChannels;

        if (refLatent is not null)
        {
            // Qwen Image Edit: concatenate reference visual tokens with target canvas tokens
            var packedRef = Pack(refLatent, latH, latW);
            numImgTokens = numTargetTokens + numTargetTokens;
            packedInput = [.. packedInput, .. packedRef];

            modulateIndex = new int[numImgTokens];
            for (int i = 0; i < numTargetTokens; i++) modulateIndex[i] = 0; // target: 0
            for (int i = numTargetTokens; i < numImgTokens; i++) modulateIndex[i] = 1; // ref: 1
        }

        // 2. Input projections
        var imgTokens = Linear("img_in", packedInput, _shape.InChannels, _shape.HiddenDim);
        var txtTokens = Linear("txt_in", TxtNorm(textContext), _shape.ContextDim, _shape.HiddenDim);

        // 3. Timestep embedding (sinusoidal 256 -> linear 3072 -> silu -> linear 3072)
        var tEmb = ComputeTimestepEmbedding(timestep);

        // 4. 3D-RoPE positional encoding
        var (cos, sin) = GetOrComputeRope(numTxtTokens, patchH, patchW, given);

        // 5. 60 MM-DiT Transformer blocks
        for (int b = 0; b < _numLayers; b++)
        {
            string p = $"transformer_blocks.{b}";
            (imgTokens, txtTokens) = TransformerBlock(p, imgTokens, txtTokens, tEmb, cos, sin, numImgTokens, numTxtTokens, modulateIndex);
            OnBlockOutputCpu?.Invoke(b, imgTokens);
            OnBlockStateCpu?.Invoke(b, imgTokens, txtTokens);
        }

        // 6. Final layer norm and projection -- real checkpoint key names are `norm_out.linear`
        // (AdaLN shift/scale) and `proj_out` (final projection), NOT `final_layer.*` (a real bug
        // found via KeyNotFoundException on the first real-weight run, 2026-09-18 -- confirmed
        // against the checkpoint's own tensor names, not guessed).
        // Real reference chunks this into [scale, shift] (in that order) and applies
        // Flux::modulate's x*(1+scale)+shift -- the `1+scale` offset is easy to miss since
        // DiffusionOps.LayerNorm's generic weight/bias multiply doesn't add it implicitly (found
        // by direct comparison against AdaLayerNormContinuous::forward, not assumed).
        return FinalLayerCpu(imgTokens, tEmb, numTargetTokens, latH, latW);
    }

    /// <summary>CPU final layer (norm_out AdaLN + proj_out + unpatchify). Shared by
    /// <see cref="Forward"/> and the hybrid tail of <see cref="ForwardGpu"/>.</summary>
    private float[] FinalLayerCpu(float[] imgTokens, float[] tEmb, int numTargetTokens, int latH, int latW)
    {
        var finalNorm = Linear("norm_out.linear", DiffusionOpsSilu(tEmb), _shape.HiddenDim, _shape.HiddenDim * 2);
        var finalScale = finalNorm.AsSpan(0, _shape.HiddenDim);
        var finalShift = finalNorm.AsSpan(_shape.HiddenDim, _shape.HiddenDim);
        var finalGamma = new float[_shape.HiddenDim];
        for (int d = 0; d < _shape.HiddenDim; d++) finalGamma[d] = 1.0f + finalScale[d];

        // Extract target canvas tokens (first numTargetTokens)
        var targetTokens = imgTokens.AsSpan(0, numTargetTokens * _shape.HiddenDim).ToArray();
        var normImg = (float[])targetTokens.Clone();
        DiffusionOps.LayerNorm(normImg, finalGamma, finalShift, _shape.HiddenDim);

        var outPacked = Linear("proj_out", normImg, _shape.HiddenDim, _shape.InChannels);

        // Unpack patches [numTargetTokens, 64] -> [16, latH, latW]
        return Unpack(outPacked, latH, latW);
    }

    private (float[] imgOut, float[] txtOut) TransformerBlock(
        string prefix,
        float[] img,
        float[] txt,
        float[] tEmb,
        float[] cos,
        float[] sin,
        int numImg,
        int numTxt,
        int[]? modulateIndex)
    {
        // 1. Modulations
        var imgMod = Linear($"{prefix}.img_mod.1", DiffusionOpsSilu(tEmb), _shape.HiddenDim, _shape.HiddenDim * 6);
        var txtMod = Linear($"{prefix}.txt_mod.1", DiffusionOpsSilu(tEmb), _shape.HiddenDim, _shape.HiddenDim * 6);

        var imgS1 = imgMod.AsSpan(0 * _shape.HiddenDim, _shape.HiddenDim);
        var imgSc1 = imgMod.AsSpan(1 * _shape.HiddenDim, _shape.HiddenDim);
        var imgG1 = imgMod.AsSpan(2 * _shape.HiddenDim, _shape.HiddenDim);
        var imgS2 = imgMod.AsSpan(3 * _shape.HiddenDim, _shape.HiddenDim);
        var imgSc2 = imgMod.AsSpan(4 * _shape.HiddenDim, _shape.HiddenDim);
        var imgG2 = imgMod.AsSpan(5 * _shape.HiddenDim, _shape.HiddenDim);

        var txtS1 = txtMod.AsSpan(0 * _shape.HiddenDim, _shape.HiddenDim);
        var txtSc1 = txtMod.AsSpan(1 * _shape.HiddenDim, _shape.HiddenDim);
        var txtG1 = txtMod.AsSpan(2 * _shape.HiddenDim, _shape.HiddenDim);
        var txtS2 = txtMod.AsSpan(3 * _shape.HiddenDim, _shape.HiddenDim);
        var txtSc2 = txtMod.AsSpan(4 * _shape.HiddenDim, _shape.HiddenDim);
        var txtG2 = txtMod.AsSpan(5 * _shape.HiddenDim, _shape.HiddenDim);

        // 2. Modulated norm1 -- real reference (examples/stable-diffusion.cpp/src/model/diffusion/
        // qwen_image.hpp) applies an affine-free LayerNorm (img_norm1/txt_norm1, both constructed
        // with elementwise_affine=false, i.e. no learnable weight -- LayerNormNoAffine is the exact
        // match) BEFORE Flux::modulate, not a direct modulate of the raw residual stream. Missing
        // this caused HunyuanVideoModel to blow up to NaN by block 8 of 20 on a real checkpoint
        // (docs/086, 2026-09-18) -- fixed proactively here after finding the identical gap by
        // inspection, confirmed against this model's own real C++ reference before applying.
        var normedImg1 = (float[])img.Clone();
        DiffusionOps.LayerNormNoAffine(normedImg1, _shape.HiddenDim);
        normedImg1 = Modulate(normedImg1, numImg, imgS1, imgSc1, modulateIndex);
        var normedTxt1 = (float[])txt.Clone();
        DiffusionOps.LayerNormNoAffine(normedTxt1, _shape.HiddenDim);
        normedTxt1 = Modulate(normedTxt1, numTxt, txtS1, txtSc1, null);

        // 3. Joint Attention
        var (imgAttn, txtAttn) = JointAttention($"{prefix}.attn", normedImg1, normedTxt1, cos, sin, numImg, numTxt);

        // 4. Apply gate1 & residual
        ApplyGatedResidual(img, imgAttn, numImg, imgG1, modulateIndex);
        ApplyGatedResidual(txt, txtAttn, numTxt, txtG1, null);

        // 5. Modulated norm2 + MLP
        var normedImg2 = (float[])img.Clone();
        DiffusionOps.LayerNormNoAffine(normedImg2, _shape.HiddenDim);
        normedImg2 = Modulate(normedImg2, numImg, imgS2, imgSc2, modulateIndex);
        var normedTxt2 = (float[])txt.Clone();
        DiffusionOps.LayerNormNoAffine(normedTxt2, _shape.HiddenDim);
        normedTxt2 = Modulate(normedTxt2, numTxt, txtS2, txtSc2, null);

        var imgMlp = FeedForward($"{prefix}.img_mlp", normedImg2, numImg);
        var txtMlp = FeedForward($"{prefix}.txt_mlp", normedTxt2, numTxt);

        ApplyGatedResidual(img, imgMlp, numImg, imgG2, modulateIndex);
        ApplyGatedResidual(txt, txtMlp, numTxt, txtG2, null);

        return (img, txt);
    }

    private (float[] imgAttn, float[] txtAttn) JointAttention(
        string prefix,
        float[] img,
        float[] txt,
        float[] cos,
        float[] sin,
        int numImg,
        int numTxt)
    {
        int totalSeq = numTxt + numImg;

        var imgQ = Linear($"{prefix}.to_q", img, _shape.HiddenDim, _shape.HiddenDim);
        var imgK = Linear($"{prefix}.to_k", img, _shape.HiddenDim, _shape.HiddenDim);
        var imgV = Linear($"{prefix}.to_v", img, _shape.HiddenDim, _shape.HiddenDim);

        var txtQ = Linear($"{prefix}.add_q_proj", txt, _shape.HiddenDim, _shape.HiddenDim);
        var txtK = Linear($"{prefix}.add_k_proj", txt, _shape.HiddenDim, _shape.HiddenDim);
        var txtV = Linear($"{prefix}.add_v_proj", txt, _shape.HiddenDim, _shape.HiddenDim);

        RmsNormHeads(imgQ, numImg, _shape.Heads, HeadDim, SmallWeight($"{prefix}.norm_q.weight"));
        RmsNormHeads(imgK, numImg, _shape.Heads, HeadDim, SmallWeight($"{prefix}.norm_k.weight"));
        RmsNormHeads(txtQ, numTxt, _shape.Heads, HeadDim, SmallWeight($"{prefix}.norm_added_q.weight"));
        RmsNormHeads(txtK, numTxt, _shape.Heads, HeadDim, SmallWeight($"{prefix}.norm_added_k.weight"));

        var q = ConcatSequences(txtQ, imgQ, numTxt, numImg);
        var k = ConcatSequences(txtK, imgK, numTxt, numImg);
        var v = ConcatSequences(txtV, imgV, numTxt, numImg);

        // Apply 3D-RoPE (repeated if multi-token edit sequence)
        int ropeSeq = Math.Min(totalSeq, cos.Length / HeadDim);
        QwenImageRoPE.ApplyRoPE(q, cos, sin, ropeSeq, _shape.Heads, HeadDim);
        QwenImageRoPE.ApplyRoPE(k, cos, sin, ropeSeq, _shape.Heads, HeadDim);

        var attnOut = MultiHeadAttention(q, k, v, totalSeq, _shape.Heads, HeadDim);

        var txtAttnSlice = attnOut.AsSpan(0, numTxt * _shape.HiddenDim).ToArray();
        var imgAttnSlice = attnOut.AsSpan(numTxt * _shape.HiddenDim, numImg * _shape.HiddenDim).ToArray();

        var finalImg = Linear($"{prefix}.to_out.0", imgAttnSlice, _shape.HiddenDim, _shape.HiddenDim);
        var finalTxt = Linear($"{prefix}.to_add_out", txtAttnSlice, _shape.HiddenDim, _shape.HiddenDim);

        return (finalImg, finalTxt);
    }

    // Shared tiled/AVX2 attention (same [seq, heads*headDim] layout). This was a scalar,
    // single-threaded loop with a per-row allocation and a 3072-float stride through V in P·V:
    // ~27 G multiply-adds per forward on one core, most of Qwen Image's CPU step time.
    private static float[] MultiHeadAttention(float[] q, float[] k, float[] v, int seqLen, int numHeads, int headDim)
        => DiffusionOps.MultiHeadAttention(q, k, v, seqLen, seqLen, numHeads, headDim);

    private static void RmsNormHeads(float[] qk, int seqLen, int numHeads, int headDim, float[] gamma)
    {
        for (int s = 0; s < seqLen; s++)
        {
            for (int h = 0; h < numHeads; h++)
            {
                int off = (s * numHeads + h) * headDim;
                float sumSq = 0f;
                for (int d = 0; d < headDim; d++)
                {
                    float val = qk[off + d];
                    sumSq += val * val;
                }
                float invRms = 1.0f / MathF.Sqrt(sumSq / headDim + 1e-6f);
                for (int d = 0; d < headDim; d++)
                    qk[off + d] = qk[off + d] * invRms * gamma[d];
            }
        }
    }

    // Small per-block tensors (QK-norm gammas) cached: GetWeight is a locked disk read.
    private float[] SmallWeight(string name) => _biasCache.GetOrAdd("w:" + name, _ => GetWeight(name))!;

    private float[] ConcatSequences(float[] a, float[] b, int lenA, int lenB)
    {
        var result = new float[(lenA + lenB) * _shape.HiddenDim];
        Array.Copy(a, 0, result, 0, lenA * _shape.HiddenDim);
        Array.Copy(b, 0, result, lenA * _shape.HiddenDim, lenB * _shape.HiddenDim);
        return result;
    }

    private float[] FeedForward(string prefix, float[] x, int seqLen)
    {
        // Real reference (examples/stable-diffusion.cpp/src/model/diffusion/qwen_image.hpp,
        // block.hpp's shared FeedForward): img_mlp/txt_mlp are BOTH constructed with
        // Activation::GELU, NOT the default GEGLU -- a plain net.0=GELU(dim,inner_dim) (Linear then
        // gelu, no gating) followed by net.2's down-projection. Confirmed directly against the real
        // checkpoint too: transformer_blocks.N.img_mlp.net.0.proj.weight is [3072,12288]
        // (dim->4*dim, single width), not [3072,24576] (which a GEGLU gate+value split would need)
        // -- a real bug found via ArgumentOutOfRangeException on the first real-weight run
        // (2026-09-18), not a guess.
        int intermediateDim = _shape.HiddenDim * 4;
        var up = Linear($"{prefix}.net.0.proj", x, _shape.HiddenDim, intermediateDim);
        DiffusionOps.GeluInPlace(up.AsSpan(0, seqLen * intermediateDim)); // parallel, same tanh GELU
        return Linear($"{prefix}.net.2", up, intermediateDim, _shape.HiddenDim);
    }

    private float[] Modulate(float[] x, int seqLen, ReadOnlySpan<float> shift, ReadOnlySpan<float> scale, int[]? index)
    {
        var outF = new float[x.Length];
        for (int i = 0; i < seqLen; i++)
        {
            int off = i * _shape.HiddenDim;
            float factor = (index is not null && index[i] == 1) ? 0.0f : 1.0f;
            for (int d = 0; d < _shape.HiddenDim; d++)
            {
                float val = x[off + d];
                outF[off + d] = val * (1.0f + scale[d] * factor) + shift[d] * factor;
            }
        }
        return outF;
    }

    private void ApplyGatedResidual(float[] x, float[] branch, int seqLen, ReadOnlySpan<float> gate, int[]? index)
    {
        for (int i = 0; i < seqLen; i++)
        {
            int off = i * _shape.HiddenDim;
            float factor = (index is not null && index[i] == 1) ? 1.0f : gate[0];
            for (int d = 0; d < _shape.HiddenDim; d++)
                x[off + d] += branch[off + d] * gate[d];
        }
    }

    private float[] ComputeTimestepEmbedding(float timestep)
    {
        // REAL BUG FOUND AND FIXED 2026-09-18 (docs/089's checkerboard-artifact investigation):
        // this call was missing flipSinToCos: true. The real reference's own timestep-embedding op
        // (examples/stable-diffusion.cpp/ggml/src/ggml-cpu/ops.cpp's
        // ggml_compute_forward_timestep_embedding_f32: `embed_data[j] = cosf(arg);
        // embed_data[j+half] = sinf(arg);`) fills [cos, sin] order -- the same flip_sin_to_cos=true
        // convention already found missing for Wan's and LTX-Video's own timestep embeddings this
        // project's history (same shared-helper default-false bug class, independently recurring a
        // third time here). Every AdaLN modulation in the DiT derives from this one value.
        var emb = _shape.IsMageFlow ? MageFlowTimeWaves(timestep) : DiffusionOps.SinusoidalTimestepEmbedding(timestep, flipSinToCos: true);
        var t0 = Linear("time_text_embed.timestep_embedder.linear_1", emb, 256, _shape.HiddenDim);
        DiffusionOps.SiluInPlace(t0);
        return Linear("time_text_embed.timestep_embedder.linear_2", t0, _shape.HiddenDim, _shape.HiddenDim);
    }

    /// <summary>The time as waves, each number rounded to 16 bits (BF16) as during Mage-Flow's training: without that, its pictures are worse.</summary>
    internal static float[] MageFlowTimeWaves(float timestep)
    {
        const int half = 128;
        var waves = new float[2 * half];
        float level = RoundToBf16(timestep / 1000f);
        for (int i = 0; i < half; i++)
        {
            float angle = level * RoundToBf16(MathF.Exp(-MathF.Log(10000f) * i / half)) * 1000f;
            (waves[i], waves[half + i]) = (RoundToBf16(MathF.Cos(angle)), RoundToBf16(MathF.Sin(angle)));
        }
        return waves;
    }

    /// <summary>To the nearest number with 8 significant bits; halfway goes to the even one.</summary>
    internal static float RoundToBf16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        return BitConverter.UInt32BitsToSingle((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000);
    }

    private static float[] DiffusionOpsSilu(float[] x)
    {
        var res = (float[])x.Clone();
        DiffusionOps.SiluInPlace(res);
        return res;
    }

    private float[] Linear(string name, float[] x, int inDim, int outDim)
    {
        string wName = Resolve($"{name}.weight");
        string bName = Resolve($"{name}.bias");
        // Cached: ReadF32 is a locked disk read, and this ran for every Linear of every block and step.
        float[]? b = _biasCache.GetOrAdd(bName, n => _weights.Contains(n) ? _weights.ReadF32(n) : null);
        int rows = x.Length / inDim;
        var result = new float[rows * outDim];
        // Inputs stay in FP32: rounded to 8 bits, the few-row products (time and modulation) moved the velocity as far as a wrong weight does (2026-12-24).
        _cache.Linear(wName, x, b ?? ReadOnlySpan<float>.Empty, result, rows, inDim, outDim, allowQ8: false);
        return result;
    }

    /// <summary>Latent [16, h, w] to rows of 2x2 cells, channel by channel.</summary>
    public static float[] PackLatents(float[] latents, int latH, int latW) => EulerFlowScheduler.PackLatent(latents, OutChannels, latH, latW, PatchSize);

    public static float[] UnpackLatents(float[] packed, int latH, int latW) => EulerFlowScheduler.UnpackLatent(packed, OutChannels, latH, latW, PatchSize);

    /// <summary>The rows of the picture being drawn, then those of the given ones.</summary>
    private float[] PackAll(float[] latent, int h, int w, IReadOnlyList<GivenPicture>? given) =>
        given is { Count: > 0 } ? [.. Pack(latent, h, w), .. given.SelectMany(g => Pack(g.Latent, g.H, g.W))] : Pack(latent, h, w);

    private float[] Pack(float[] latent, int h, int w) => EulerFlowScheduler.PackLatent(latent, _shape.Channels, h, w, _shape.PatchSize);

    private float[] Unpack(float[] packed, int h, int w) => EulerFlowScheduler.UnpackLatent(packed, _shape.Channels, h, w, _shape.PatchSize);

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _residentGpuWorkspace?.Dispose();
            _residentGpuWeights?.Dispose();
            _cache.Dispose();
            _weights.Dispose();
        }
    }
}
