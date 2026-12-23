using System.Buffers;
using System.Numerics.Tensors;
using OpenTail.Stingray.Vulkan;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.SD3;

/// <summary>
/// Multimodal Diffusion Transformer (MMDiT) for Stable Diffusion 3 / 3.5.
/// Supports dual-stream joint transformer blocks and single-stream self-attention blocks.
/// Supports CPU SIMD and Vulkan GPU SGEMM.
/// </summary>
public sealed class MMDiTModel : IDisposable
{
    private readonly CachedWeightReader _weightReader;
    private readonly IComputeBackend? _backend;
    private readonly Dictionary<string, CoreTensor>? _gpuWeights;
    private readonly QuantizedWeightCache _quantizedCache;
    private readonly Dictionary<string, float[]?> _biasCache = new(StringComparer.Ordinal);
    private MMDiTGpuWeights? _residentGpuWeights;
    private MMDiTGpuWorkspace? _residentGpuWorkspace;

    /// <summary>
    /// Performance follow-up to the 2026-09-20 context-cache-corruption fix (docs/094 Phase 1):
    /// caches the CLEAN, NEVER-mutated projected context (post context_embedder Sgemm+bias, before
    /// any block's residual updates touch it) per <c>textContext</c> array reference -- restoring
    /// the "compute the projection once per Generate() call, not once per denoising step" win the
    /// old (buggy) `_cachedContextGpu` was going for, but safely this time: every `ForwardGpu` call
    /// still gets its OWN fresh, independent mutable working tensor (GPU-side device-to-device
    /// copy from this cache via `VulkanBackend.RecordComputeCopy`, never the cached tensor itself),
    /// so nothing downstream can ever corrupt what's stored here. Mirrors how the real C++
    /// reference (`examples/stable-diffusion.cpp`, ggml) handles this: ggml's graph-based execution
    /// model computes conditioning once before the sampling loop and treats it as an immutable
    /// graph leaf by construction (every op produces a fresh output tensor, never mutates an input
    /// in place) -- this cache/copy pattern reproduces that same invariant explicitly, since this
    /// codebase's GPU ops write in-place rather than being purely functional.
    /// </summary>
    private readonly Dictionary<float[], CoreTensor> _cachedCleanContextGpu = new(ReferenceEqualityComparer.Instance);

    /// <summary>Cached CLEAN (never mutated) cropped positional-embedding slice, GPU-resident, keyed
    /// by (imgH, imgW) -- same safety pattern as `_cachedCleanContextGpu`. A real generation always
    /// uses one fixed image size across all its denoising steps, so this is computed (a cheap
    /// `Span`-level crop of the CPU-resident `_posEmbed`, never the full 432MB tensor) and uploaded
    /// once, then reused via `AddInPlace` every call. 2026-09-20 perf pass, docs/094 Phase 1.</summary>
    private readonly Dictionary<(int, int), CoreTensor> _cachedCroppedPosEmbedGpu = new();

    /// <summary>
    /// Diagnostic-only early-exit (2026-09-20 GPU bisection): when set (0-based, inclusive), both
    /// <see cref="Forward"/> and <see cref="ForwardGpu"/> stop running joint blocks after this index
    /// and go straight to the final layer -- letting a test binary-search which block first
    /// introduces a CPU/GPU divergence, without downloading mid-GPU-batch (which would require
    /// breaking the BeginBatch/EndBatch command recording this path depends on for its GPU-resident
    /// performance). Null (default) runs the real, full Depth.
    /// </summary>
    public int? MaxBlockIndexForDiagnostic;

    /// <summary>Diagnostic-only (2026-09-20 GPU bisection): when true, skips the dual-attention
    /// (attn2) pass in BOTH <see cref="Forward"/> and <see cref="ForwardGpu"/> for blocks that have
    /// it, to test whether dual-attention specifically is the source of a CPU/GPU divergence.</summary>
    public bool SkipDualAttnForDiagnostic;

    /// <summary>Diagnostic-only (2026-09-20 GPU bisection): which block index DiagnosticStopStage
    /// applies to. Default 0.</summary>
    public int DiagnosticStopBlockIndex;

    /// <summary>Diagnostic-only (2026-09-20 GPU bisection): when set, <see cref="ForwardGpu"/> ends
    /// the batch and downloads intermediate GPU buffers right after block 0's named stage, storing
    /// them here and returning a dummy result -- lets a test compare against the CPU path's own
    /// plain-array workspace state at the exact same point without breaking GPU batching normally.
    /// Values: "mod" (after modulation Sgemm+bias, before any norm/attention), "qkv" (after QKV
    /// projection+bias+unpack, before QK-norm), "attn" (after joint attention, before proj).</summary>
    public string? DiagnosticStopStage;
    public float[]? DiagnosticImgModOut;
    public float[]? DiagnosticTxtModOut;
    public float[]? DiagnosticQOut;
    public float[]? DiagnosticKOut;
    public float[]? DiagnosticAttnOut;

    /// <summary>True when this model runs on a GPU backend. `Forward` locks `this` for the whole
    /// GPU call (a single Vulkan context can't run two forward passes concurrently), so callers
    /// doing cond/uncond CFG passes should call sequentially rather than via `Parallel.Invoke` when
    /// this is true -- the parallel dispatch buys nothing (still fully serialized by the lock) and
    /// only adds thread-pool scheduling/lock-contention overhead on top (2026-09-20 perf pass,
    /// docs/094 Phase 1).</summary>
    public bool IsGpuBacked => _backend is not null;

    public int HiddenSize { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int Depth { get; }
    public int InChannels { get; }
    public int OutChannels { get; }
    public int PatchSize { get; }
    public int ContextSize { get; }
    public int AdmInChannels { get; }

    public MMDiTModel(
        IWeightLoader weights,
        string prefix = "model.diffusion_model.",
        int hiddenSize = 1536,
        int numHeads = 24,
        int depth = 24,
        int inChannels = 16,
        int outChannels = 16,
        int patchSize = 2,
        int contextSize = 4096,
        int admInChannels = 2048,
        IComputeBackend? backend = null)
    {
        _weightReader = new CachedWeightReader(weights, prefix);
        _quantizedCache = new QuantizedWeightCache(weights, prefix);
        HiddenSize = hiddenSize;
        NumHeads = numHeads;
        HeadDim = hiddenSize / numHeads;
        Depth = depth;
        InChannels = inChannels;
        OutChannels = outChannels;
        PatchSize = patchSize;
        ContextSize = contextSize;
        AdmInChannels = admInChannels;
        _backend = backend;
        if (_backend is not null)
            _gpuWeights = new Dictionary<string, CoreTensor>(StringComparer.Ordinal);
    }

    private float[] GetWeight(string name) => _weightReader.Get(name);

    private float[]? TryGetWeight(string name) => _weightReader.TryGet(name);

    // Real, checkpoint-stored 2D sincos positional embedding (`pos_embed`, real shape
    // [1, PosEmbedMaxSize^2, HiddenSize] flattened) -- see AddCroppedPosEmbed's call site doc
    // comment. Lazily loaded once and cached; PosEmbedMaxSize (384) is derived from the tensor's
    // own real length, not hardcoded, so this stays correct if a different-size checkpoint variant
    // is ever loaded.
    private float[]? _posEmbed;
    private int _posEmbedMaxSize;

    private unsafe void AddCroppedPosEmbed(float[] x, int numImgTokens, int imgH, int imgW)
    {
        if (_posEmbed is null)
        {
            _posEmbed = GetWeight("pos_embed");
            _posEmbedMaxSize = (int)Math.Round(Math.Sqrt(_posEmbed.Length / (double)HiddenSize));
        }

        int top = (_posEmbedMaxSize - imgH) / 2;
        int left = (_posEmbedMaxSize - imgW) / 2;

        // Diagnostic-only (2026-09-21, composition/left-shift bisection): lets a test force the
        // crop origin away from center to see whether the generated subject's position tracks it --
        // a decisive way to confirm or rule out the pos_embed crop as the source of the still-open
        // left-shift bug. No effect unless the env vars are set (zero prod cost).
        string? topOverride = Environment.GetEnvironmentVariable("STINGRAY_SD3_POSEMBED_TOP");
        string? leftOverride = Environment.GetEnvironmentVariable("STINGRAY_SD3_POSEMBED_LEFT");
        if (topOverride is not null && int.TryParse(topOverride, out int t)) top = t;
        if (leftOverride is not null && int.TryParse(leftOverride, out int l)) left = l;

        fixed (float* xp = x, pep = _posEmbed)
        {
            for (int py = 0; py < imgH; py++)
            {
                for (int px = 0; px < imgW; px++)
                {
                    int tokenIdx = py * imgW + px;
                    int gridIdx = (top + py) * _posEmbedMaxSize + (left + px);
                    var dst = new Span<float>(xp + (long)tokenIdx * HiddenSize, HiddenSize);
                    var src = new ReadOnlySpan<float>(pep + (long)gridIdx * HiddenSize, HiddenSize);
                    TensorPrimitives.Add(dst, src, dst);
                }
            }
        }
    }

    /// <summary>GPU-resident equivalent of <see cref="AddCroppedPosEmbed"/>: returns a cached,
    /// device-resident, CLEAN (never mutated) cropped [numImgTokens, HiddenSize] tensor, uploaded
    /// once per unique (imgH, imgW) via a real CPU-side crop of `_posEmbed` (not the full 432MB
    /// tensor). Caller adds it via `AddInPlace`, batched with the rest of `ForwardGpu`.</summary>
    private unsafe CoreTensor GetCroppedPosEmbedGpu(int numImgTokens, int imgH, int imgW)
    {
        lock (_cachedCroppedPosEmbedGpu)
        {
            var key = (imgH, imgW);
            if (_cachedCroppedPosEmbedGpu.TryGetValue(key, out var cached)) return cached;

            if (_posEmbed is null)
            {
                _posEmbed = GetWeight("pos_embed");
                _posEmbedMaxSize = (int)Math.Round(Math.Sqrt(_posEmbed.Length / (double)HiddenSize));
            }

            int top = (_posEmbedMaxSize - imgH) / 2;
            int left = (_posEmbedMaxSize - imgW) / 2;

            var cropped = new float[numImgTokens * HiddenSize];
            fixed (float* cp = cropped, pep = _posEmbed)
            {
                for (int py = 0; py < imgH; py++)
                for (int px = 0; px < imgW; px++)
                {
                    int tokenIdx = py * imgW + px;
                    int gridIdx = (top + py) * _posEmbedMaxSize + (left + px);
                    new ReadOnlySpan<float>(pep + (long)gridIdx * HiddenSize, HiddenSize)
                        .CopyTo(new Span<float>(cp + (long)tokenIdx * HiddenSize, HiddenSize));
                }
            }

            var gpu = _backend!.Upload(cropped.AsSpan(), TensorShape.D2(numImgTokens, HiddenSize), exact: true);
            _cachedCroppedPosEmbedGpu[key] = gpu;
            return gpu;
        }
    }

    private sealed class Workspace : IDisposable
    {
        public readonly float[] Q;
        public readonly float[] K;
        public readonly float[] V;
        public readonly float[] AttnOut;
        public readonly float[] NormedImg;
        public readonly float[] NormedImg2;
        public readonly float[] NormedTxt;
        public readonly float[] QkvImg;
        public readonly float[] QkvTxt;
        public readonly float[] OutImg;
        public readonly float[] OutTxt;
        public readonly float[] MlpBuf;
        public readonly float[] ImgMod;
        public readonly float[] TxtMod;
        public readonly float[] Scores;
        public readonly float[] TVecSilu;

        public Workspace(int totalTokens, int numImgTokens, int numTextTokens, int hiddenSize, int numHeads)
        {
            int maxTokens = Math.Max(totalTokens, Math.Max(numImgTokens, numTextTokens));
            int mlpHidden = hiddenSize * 4;
            Q = ArrayPool<float>.Shared.Rent(totalTokens * hiddenSize);
            K = ArrayPool<float>.Shared.Rent(totalTokens * hiddenSize);
            V = ArrayPool<float>.Shared.Rent(totalTokens * hiddenSize);
            AttnOut = ArrayPool<float>.Shared.Rent(totalTokens * hiddenSize);
            NormedImg = ArrayPool<float>.Shared.Rent(numImgTokens * hiddenSize);
            NormedImg2 = ArrayPool<float>.Shared.Rent(numImgTokens * hiddenSize);
            NormedTxt = ArrayPool<float>.Shared.Rent(numTextTokens * hiddenSize);
            QkvImg = ArrayPool<float>.Shared.Rent(numImgTokens * 3 * hiddenSize);
            QkvTxt = ArrayPool<float>.Shared.Rent(numTextTokens * 3 * hiddenSize);
            OutImg = ArrayPool<float>.Shared.Rent(numImgTokens * hiddenSize);
            OutTxt = ArrayPool<float>.Shared.Rent(numTextTokens * hiddenSize);
            MlpBuf = ArrayPool<float>.Shared.Rent(maxTokens * mlpHidden);
            ImgMod = ArrayPool<float>.Shared.Rent(9 * hiddenSize);
            TxtMod = ArrayPool<float>.Shared.Rent(6 * hiddenSize);
            Scores = ArrayPool<float>.Shared.Rent(numHeads * totalTokens);
            TVecSilu = ArrayPool<float>.Shared.Rent(hiddenSize);
        }

        public void Dispose()
        {
            ArrayPool<float>.Shared.Return(Q);
            ArrayPool<float>.Shared.Return(K);
            ArrayPool<float>.Shared.Return(V);
            ArrayPool<float>.Shared.Return(AttnOut);
            ArrayPool<float>.Shared.Return(NormedImg);
            ArrayPool<float>.Shared.Return(NormedImg2);
            ArrayPool<float>.Shared.Return(NormedTxt);
            ArrayPool<float>.Shared.Return(QkvImg);
            ArrayPool<float>.Shared.Return(QkvTxt);
            ArrayPool<float>.Shared.Return(OutImg);
            ArrayPool<float>.Shared.Return(OutTxt);
            ArrayPool<float>.Shared.Return(MlpBuf);
            ArrayPool<float>.Shared.Return(ImgMod);
            ArrayPool<float>.Shared.Return(TxtMod);
            ArrayPool<float>.Shared.Return(Scores);
            ArrayPool<float>.Shared.Return(TVecSilu);
        }
    }

    private static unsafe void UnpackQkv(ReadOnlySpan<float> qkv, Span<float> q, Span<float> k, Span<float> v, int dstTokenStart, int tokenCount, int dim)
    {
        fixed (float* pQkv = qkv, pQ = q, pK = k, pV = v)
        {
            float* pQkvLocal = pQkv;
            float* pQLocal = pQ;
            float* pKLocal = pK;
            float* pVLocal = pV;

            DiffusionParallel.For(0, tokenCount, i =>
            {
                int srcOff = i * 3 * dim;
                int dstOff = (dstTokenStart + i) * dim;
                new ReadOnlySpan<float>(pQkvLocal + srcOff, dim).CopyTo(new Span<float>(pQLocal + dstOff, dim));
                new ReadOnlySpan<float>(pQkvLocal + srcOff + dim, dim).CopyTo(new Span<float>(pKLocal + dstOff, dim));
                new ReadOnlySpan<float>(pQkvLocal + srcOff + 2 * dim, dim).CopyTo(new Span<float>(pVLocal + dstOff, dim));
            });
        }
    }

    /// <summary>Per-head RMSNorm (no bias) applied in place, using a real ln_q/ln_k.weight tensor
    /// if present; no-op if the checkpoint doesn't declare it for this block.</summary>
    private unsafe void ApplyHeadRmsNorm(Span<float> x, string weightName, int n, int numHeads, int headDim)
    {
        var w = TryGetWeight($"{weightName}.weight");
        if (w is null) return;

        fixed (float* pX = x, pW = w)
        {
            float* pXLocal = pX;
            float* pWLocal = pW;

            DiffusionParallel.For(0, n * numHeads, idx =>
            {
                int t = idx / numHeads;
                int h = idx % numHeads;
                int off = (t * numHeads + h) * headDim;
                var slice = new Span<float>(pXLocal + off, headDim);
                var weightSpan = new ReadOnlySpan<float>(pWLocal, headDim);
                float sumSq = TensorPrimitives.SumOfSquares(slice);
                float invStd = 1f / MathF.Sqrt(sumSq / headDim + 1e-6f);
                for (int d = 0; d < headDim; d++)
                    slice[d] = slice[d] * invStd * weightSpan[d];
            });
        }
    }

    private CoreTensor GetGpuWeight(string name, float[] cpuWeight)
    {
        string fullName = _weightReader.Prefix + name;
        lock (_gpuWeights!)
        {
            if (_gpuWeights.TryGetValue(fullName, out var wGpu)) return wGpu;
            wGpu = _backend!.Upload(cpuWeight.AsSpan(), TensorShape.D1(cpuWeight.Length));
            _gpuWeights[fullName] = wGpu;
            return wGpu;
        }
    }
    public unsafe void Lin(string name, ReadOnlySpan<float> x, Span<float> dst, int n, int inDim, int outDim)
    {
        float[]? bF;
        lock (_biasCache)
        {
            if (!_biasCache.TryGetValue(name, out bF))
            {
                bF = TryGetWeight($"{name}.bias");
                _biasCache[name] = bF;
            }
        }

        if (bF is not null && bF.Length != outDim)
            throw new InvalidOperationException(
                $"MMDiTModel.Lin(\"{name}\"): bias buffer has {bF.Length} elements, expected outDim={outDim}.");

        if (_backend is null)
        {
            // allowQ8: false is the correct default here, not an opt-in -- see
            // QuantizedWeightCache.Linear's allowQ8 doc. A 2026-09-20 investigation found the
            // int8-activation-quantized fast path (validated only for LLM decode throughput)
            // produces real, large per-element errors on this model's wide-dynamic-range
            // activations. Confirmed NOT just the modulation call: scoping this down to only the
            // two `adaLN_modulation.1` call sites left `TestSd35GpuVsCpuParity`'s full-forward
            // maxDiff at 0.105 (barely better than the pre-fix 0.118), so attn.proj/mlp.fc1/fc2
            // (also real Q4_K tensors) genuinely need it too -- full-model allowQ8:false restores
            // maxDiff to 0.0009. This costs nothing extra on Q5_K tensors (attn.qkv/attn2.qkv):
            // Q5_K's MatVec kernels never use the int8 path regardless of this flag (confirmed by
            // reading DotQ5K's source), so the real, unavoidable cost is scoped to exactly the
            // Q4_K tensors that need it, not "everything."
            _quantizedCache.Linear($"{name}.weight", x.Slice(0, n * inDim), bF is not null ? bF.AsSpan(0, outDim) : ReadOnlySpan<float>.Empty, dst.Slice(0, n * outDim), n, inDim, outDim, allowQ8: false);
            return;
        }

        var wF = GetWeight($"{name}.weight");

        // Real checkpoint has never been run against this port before this pass -- a wrong
        // n/inDim/outDim here previously corrupted memory silently (DiffusionOps.Linear indexes
        // raw pointers with no bounds check) instead of failing loudly. Catch the mismatch here
        // with the exact call site and buffer sizes instead of an opaque AccessViolationException
        // deep in a vectorized dot product.
        if (wF.Length != (long)outDim * inDim)
            throw new InvalidOperationException(
                $"MMDiTModel.Lin(\"{name}\"): weight buffer has {wF.Length} elements, expected " +
                $"outDim*inDim = {outDim}*{inDim} = {(long)outDim * inDim}. n={n}, x.Length={x.Length} " +
                $"(expected n*inDim={(long)n * inDim}).");
        if (x.Length < (long)n * inDim)
            throw new InvalidOperationException(
                $"MMDiTModel.Lin(\"{name}\"): input buffer has {x.Length} elements, expected at least " +
                $"n*inDim = {n}*{inDim} = {(long)n * inDim}.");
        if (dst.Length < (long)n * outDim)
            throw new InvalidOperationException(
                $"MMDiTModel.Lin(\"{name}\"): dest buffer has {dst.Length} elements, expected at least " +
                $"n*outDim = {n}*{outDim} = {(long)n * outDim}.");

        var wGpu = GetGpuWeight($"{name}.weight", wF);
        var xGpu = _backend.Upload(x.Slice(0, n * inDim), TensorShape.D1(n * inDim));
        var cGpu = _backend.Allocate(TensorShape.D1(n * outDim));

        try
        {
            _backend.Sgemm(cGpu, xGpu, wGpu, n, inDim, outDim);
            _backend.Download(cGpu, dst.Slice(0, n * outDim));
        }
        finally
        {
            _backend.Free(xGpu);
            _backend.Free(cGpu);
        }

        if (bF is not null)
        {
            fixed (float* pDst = dst, pB = bF)
            {
                float* pDstLocal = pDst;
                float* pBLocal = pB;
                DiffusionParallel.For(0, n, i =>
                {
                    int off = i * outDim;
                    for (int o = 0; o < outDim; o++)
                        pDstLocal[off + o] += pBLocal[o];
                });
            }
        }
    }

    public float[] Lin(string name, float[] x, int n, int inDim, int outDim)
    {
        var res = new float[n * outDim];
        Lin(name, x.AsSpan(0, n * inDim), res.AsSpan(), n, inDim, outDim);
        return res;
    }

    public float[] ComputeTimeAndPooledEmbedding(float timestep, float[] pooledY)
    {
        // 1. Timestep Fourier embedding: [256] -> [hiddenSize]
        int dim = 256;
        var sinEmb = new float[dim];
        int half = dim / 2;
        float logMaxPeriod = MathF.Log(10000.0f);

        for (int i = 0; i < half; i++)
        {
            float freq = MathF.Exp(-logMaxPeriod * i / half);
            float arg = timestep * freq;
            sinEmb[i]        = MathF.Cos(arg);
            sinEmb[half + i] = MathF.Sin(arg);
        }

        var tEmb = Lin("t_embedder.mlp.0", sinEmb, 1, dim, HiddenSize);
        DiffusionOps.SiluInPlace(tEmb);
        tEmb = Lin("t_embedder.mlp.2", tEmb, 1, HiddenSize, HiddenSize);

        // 2. Pooled Y embedding: [2048] -> [hiddenSize]
        var yEmb = Lin("y_embedder.mlp.0", pooledY, 1, AdmInChannels, HiddenSize);
        DiffusionOps.SiluInPlace(yEmb);
        yEmb = Lin("y_embedder.mlp.2", yEmb, 1, HiddenSize, HiddenSize);

        for (int i = 0; i < HiddenSize; i++)
            tEmb[i] += yEmb[i];

        return tEmb;
    }

    private void EnsureGpuResident(int numImgTokens, int numTextTokens)
    {
        if (_backend is null) return;
        if (_residentGpuWeights is null)
        {
            _residentGpuWeights = new MMDiTGpuWeights(
                _backend,
                _weightReader.GetOnce,
                _weightReader.TryGetOnce,
                HiddenSize,
                Depth,
                HeadDim,
                InChannels,
                OutChannels,
                PatchSize,
                ContextSize,
                AdmInChannels,
                rawSource: _weightReader.TryGetRaw);
        }

        int outPatchDim = OutChannels * PatchSize * PatchSize;
        if (_residentGpuWorkspace is null ||
            _residentGpuWorkspace.NumImgTokens != numImgTokens ||
            _residentGpuWorkspace.NumTextTokens != numTextTokens)
        {
            _residentGpuWorkspace?.Dispose();
            _residentGpuWorkspace = new MMDiTGpuWorkspace(
                _backend,
                numImgTokens,
                numTextTokens,
                HiddenSize,
                outPatchDim);
        }
    }

    private unsafe float[] ForwardGpu(
        IVisionOpsBackend visionOps,
        IImageOpsBackend imageOps,
        float[] latents, float timestep, float[] textContext, float[] pooledY,
        int latH, int latW, int numTextTokens)
    {
        int p = PatchSize;
        int imgH = latH / p;
        int imgW = latW / p;
        int numImgTokens = imgH * imgW;
        int totalTokens = numImgTokens + numTextTokens;
        int inPatchDim = InChannels * p * p;
        int outPatchDim = OutChannels * p * p;

        EnsureGpuResident(numImgTokens, numTextTokens);
        var gw = _residentGpuWeights!;
        var ws = _residentGpuWorkspace!;

        // 1. Patchify latents on CPU
        var imgTokens = new float[numImgTokens * inPatchDim];
        for (int py = 0; py < imgH; py++)
        for (int px = 0; px < imgW; px++)
        {
            int tokenIdx = py * imgW + px;
            int dstBase = tokenIdx * inPatchDim;
            int idx = 0;

            for (int ic = 0; ic < InChannels; ic++)
            for (int dy = 0; dy < p; dy++)
            for (int dx = 0; dx < p; dx++)
            {
                int iy = py * p + dy;
                int ix = px * p + dx;
                imgTokens[dstBase + idx++] = latents[ic * latH * latW + iy * latW + ix];
            }
        }

        // x_embedder/t_embedder/y_embedder/context_embedder projections, and the whole 24-block
        // loop, ALL run GPU-resident inside ONE BeginBatch/EndBatch cycle (2026-09-20 perf pass,
        // docs/094 Phase 1). Previously x_embedder/t_embedder/y_embedder ran via the CPU-array
        // `Lin()` helper even on a GPU backend (Upload+Sgemm+Download, 3 separate submit+fence-wait
        // cycles per call, 6 calls total = 18 submits), then re-uploaded their CPU result back to
        // GPU. Real `STINGRAY_PROFILE_GPU_SPLIT=1` profiling found ~1294 total submit+fence-wait
        // cycles across a real 20-step generation (vs. the ~40 a naive "one batch per Forward()
        // call" model would predict) -- this unbatched setup work was roughly half of that. Moving
        // it inside the batch, using the now-GPU-resident `MMDiTGpuWeights.TEmbedder*`/`YEmbedder*`/
        // `XEmbedderWeight` weights, collapses all of it into the SAME single submit as the block
        // loop.
        bool isVulkan = _backend is VulkanBackend;
        var vulkanBackend = _backend as VulkanBackend;

        // Pre-populate both GPU-resident caches BEFORE BeginBatch(): each cache-miss path calls
        // `Upload()`, which does its own internal GPU submit -- illegal to call while a SEPARATE
        // BeginBatch/EndBatch recording session is already in progress (a real
        // "VkException: ErrorUnknown" was hit here when this was tried inside the batch). Cache
        // hits (the overwhelming common case -- both are keyed on values that don't change across
        // a generation's 20 denoising steps) are cheap TryGetValue lookups, safe to call anywhere.
        var posEmbedGpu = GetCroppedPosEmbedGpu(numImgTokens, imgH, imgW);
        CoreTensor? cleanContextForBatch = null;
        if (isVulkan)
        {
            lock (_cachedCleanContextGpu)
            {
                if (!_cachedCleanContextGpu.TryGetValue(textContext, out var cleanContext))
                {
                    var rawContextGpu = _backend!.Upload(textContext.AsSpan(0, numTextTokens * ContextSize), TensorShape.D2(numTextTokens, ContextSize), exact: true);
                    cleanContext = _backend.Allocate(TensorShape.D2(numTextTokens, HiddenSize), exact: true);
                    visionOps.Sgemm(cleanContext, rawContextGpu, gw.ContextEmbedderWeight, numTextTokens, ContextSize, HiddenSize);
                    if (gw.ContextEmbedderBias is not null)
                        imageOps.AddRowBroadcastInPlace(cleanContext, gw.ContextEmbedderBias, numTextTokens, HiddenSize);
                    _backend.Free(rawContextGpu);
                    _cachedCleanContextGpu[textContext] = cleanContext;
                }
                cleanContextForBatch = cleanContext;
            }
        }

        imageOps.BeginBatch();
        bool batchSuccess = false;
        CoreTensor imgTokensGpu = null!, sinEmbGpu = null!, pooledYGpu = null!, tEmb0Gpu = null!, yEmb0Gpu = null!, yEmbGpu = null!;
        CoreTensor xGpu = null!, cGpu = null!, tVecGpu = null!;
        try
        {
            // x_embedder: inPatchDim -> HiddenSize, plus the cropped positional embedding add --
            // entirely GPU-resident (input uploaded via the pinned zero-copy path on Vulkan; see
            // AllocatePinned/WritePinned's own doc comments for why this beats the regular
            // staging-buffer `Upload()` on this UMA iGPU).
            xGpu = _backend!.Allocate(TensorShape.D2(numImgTokens, HiddenSize));
            if (isVulkan)
            {
                imgTokensGpu = _backend.AllocatePinned(TensorShape.D2(numImgTokens, inPatchDim));
                vulkanBackend!.WritePinned(imgTokensGpu, imgTokens.AsSpan(0, numImgTokens * inPatchDim));
            }
            else
            {
                imgTokensGpu = _backend.Upload(imgTokens.AsSpan(0, numImgTokens * inPatchDim), TensorShape.D2(numImgTokens, inPatchDim), exact: true);
            }
            visionOps.Sgemm(xGpu, imgTokensGpu, gw.XEmbedderWeight, numImgTokens, inPatchDim, HiddenSize);
            if (gw.XEmbedderBias is not null)
                imageOps.AddRowBroadcastInPlace(xGpu, gw.XEmbedderBias, numImgTokens, HiddenSize);
            _backend.AddInPlace(xGpu, posEmbedGpu);

            // 2. Project text context into cGpu -- a FRESH, independent tensor every call
            // (2026-09-20 correctness fix, docs/094 Phase 1). The projection itself
            // (context_embedder Sgemm) is cached CLEAN (see `_cachedCleanContextGpu`'s own doc
            // comment, and the pre-batch cache-population block above) and copied device-to-device
            // into this call's own cGpu when available (Vulkan) -- unsafe to cache cGpu itself
            // directly, since it's also the text stream's mutable residual-connection buffer
            // throughout the block loop below (`visionOps.ScaleGateAdd(cGpu, ...)` mutates it in
            // place). Falls back to a fresh upload+Sgemm+bias every call (no caching at all) on any
            // non-Vulkan backend.
            if (isVulkan)
            {
                cGpu = _backend.Allocate(TensorShape.D2(numTextTokens, HiddenSize));
                vulkanBackend!.RecordComputeCopy(cGpu, cleanContextForBatch!);
            }
            else
            {
                var rawContextGpu = _backend.Upload(textContext.AsSpan(0, numTextTokens * ContextSize), TensorShape.D2(numTextTokens, ContextSize), exact: true);
                cGpu = _backend.Allocate(TensorShape.D2(numTextTokens, HiddenSize));
                visionOps.Sgemm(cGpu, rawContextGpu, gw.ContextEmbedderWeight, numTextTokens, ContextSize, HiddenSize);
                if (gw.ContextEmbedderBias is not null)
                    imageOps.AddRowBroadcastInPlace(cGpu, gw.ContextEmbedderBias, numTextTokens, HiddenSize);
                _backend.Free(rawContextGpu);
            }

            // 3. Time + Pooled Embedding: Fourier(timestep) -> t_embedder MLP (SiLU-gated) and
            // pooledY -> y_embedder MLP (SiLU-gated), summed, then SiLU'd once more -- all
            // GPU-resident. Real reference: `emb = linear(silu(t_emb(t) + y_emb(pooled)))` fed to
            // every block's own modulation linear; the intermediate SiLUs inside each embedder MLP
            // are the real checkpoint's own architecture (mlp = Sequential(Linear, SiLU, Linear)).
            int dim = 256;
            var sinEmb = new float[dim];
            int half = dim / 2;
            float logMaxPeriod = MathF.Log(10000.0f);
            for (int i = 0; i < half; i++)
            {
                float freq = MathF.Exp(-logMaxPeriod * i / half);
                float arg = timestep * freq;
                sinEmb[i] = MathF.Cos(arg);
                sinEmb[half + i] = MathF.Sin(arg);
            }

            if (isVulkan)
            {
                sinEmbGpu = _backend.AllocatePinned(TensorShape.D1(dim));
                vulkanBackend!.WritePinned(sinEmbGpu, sinEmb.AsSpan(0, dim));
                pooledYGpu = _backend.AllocatePinned(TensorShape.D1(AdmInChannels));
                vulkanBackend.WritePinned(pooledYGpu, pooledY.AsSpan(0, AdmInChannels));
            }
            else
            {
                sinEmbGpu = _backend.Upload(sinEmb.AsSpan(0, dim), TensorShape.D1(dim), exact: true);
                pooledYGpu = _backend.Upload(pooledY.AsSpan(0, AdmInChannels), TensorShape.D1(AdmInChannels), exact: true);
            }

            tEmb0Gpu = _backend.Allocate(TensorShape.D1(HiddenSize));
            visionOps.Sgemm(tEmb0Gpu, sinEmbGpu, gw.TEmbedder0Weight, 1, dim, HiddenSize);
            if (gw.TEmbedder0Bias is not null)
                imageOps.AddRowBroadcastInPlace(tEmb0Gpu, gw.TEmbedder0Bias, 1, HiddenSize);
            visionOps.VisionSiluInPlace(tEmb0Gpu);

            // tVecGpu accumulates tEmb, then += yEmb, then gets SiLU'd in place -- this IS the
            // final `tVecSilu` fed to every block's modulation linear; no separate clone needed
            // (the CPU path's un-SiLU'd `tVec` is never read anywhere else in ForwardGpu either).
            tVecGpu = _backend.Allocate(TensorShape.D1(HiddenSize));
            visionOps.Sgemm(tVecGpu, tEmb0Gpu, gw.TEmbedder2Weight, 1, HiddenSize, HiddenSize);
            if (gw.TEmbedder2Bias is not null)
                imageOps.AddRowBroadcastInPlace(tVecGpu, gw.TEmbedder2Bias, 1, HiddenSize);

            yEmb0Gpu = _backend.Allocate(TensorShape.D1(HiddenSize));
            visionOps.Sgemm(yEmb0Gpu, pooledYGpu, gw.YEmbedder0Weight, 1, AdmInChannels, HiddenSize);
            if (gw.YEmbedder0Bias is not null)
                imageOps.AddRowBroadcastInPlace(yEmb0Gpu, gw.YEmbedder0Bias, 1, HiddenSize);
            visionOps.VisionSiluInPlace(yEmb0Gpu);

            yEmbGpu = _backend.Allocate(TensorShape.D1(HiddenSize));
            visionOps.Sgemm(yEmbGpu, yEmb0Gpu, gw.YEmbedder2Weight, 1, HiddenSize, HiddenSize);
            if (gw.YEmbedder2Bias is not null)
                imageOps.AddRowBroadcastInPlace(yEmbGpu, gw.YEmbedder2Bias, 1, HiddenSize);

            _backend.AddInPlace(tVecGpu, yEmbGpu);
            visionOps.VisionSiluInPlace(tVecGpu);

            // 4. Joint MMDiT Transformer Blocks (100% GPU Resident)
            int gpuMaxBlock = MaxBlockIndexForDiagnostic ?? Depth - 1;
            for (int b = 0; b <= gpuMaxBlock; b++)
            {
                var bw = gw.JointBlocks[b];
                int imgModChunks = bw.ImgModChunks;
                int txtModChunks = bw.TxtModChunks;

                // Modulations
                visionOps.Sgemm(ws.ImgMod, tVecGpu, bw.ImgModWeight, 1, HiddenSize, imgModChunks * HiddenSize);
                imageOps.AddRowBroadcastInPlace(ws.ImgMod, bw.ImgModBias, 1, imgModChunks * HiddenSize);

                visionOps.Sgemm(ws.TxtMod, tVecGpu, bw.TxtModWeight, 1, HiddenSize, txtModChunks * HiddenSize);
                imageOps.AddRowBroadcastInPlace(ws.TxtMod, bw.TxtModBias, 1, txtModChunks * HiddenSize);

                if (b == DiagnosticStopBlockIndex && DiagnosticStopStage == "mod")
                {
                    imageOps.EndBatch();
                    batchSuccess = true;
                    DiagnosticImgModOut = new float[imgModChunks * HiddenSize];
                    DiagnosticTxtModOut = new float[txtModChunks * HiddenSize];
                    _backend.Download(ws.ImgMod, DiagnosticImgModOut);
                    _backend.Download(ws.TxtMod, DiagnosticTxtModOut);
                    return new float[OutChannels * latH * latW];
                }

                // ModulateNorm
                visionOps.AdaLNModulate(ws.NormedImg, xGpu, ws.ImgMod, numImgTokens, HiddenSize, shiftOffset: 0, scaleOffset: HiddenSize, isRmsNorm: false, eps: 1e-6f);
                visionOps.AdaLNModulate(ws.NormedTxt, cGpu, ws.TxtMod, numTextTokens, HiddenSize, shiftOffset: 0, scaleOffset: HiddenSize, isRmsNorm: false, eps: 1e-6f);

                if (bw.DualAttn)
                {
                    visionOps.AdaLNModulate(ws.NormedImg2, xGpu, ws.ImgMod, numImgTokens, HiddenSize, shiftOffset: 6 * HiddenSize, scaleOffset: 7 * HiddenSize, isRmsNorm: false, eps: 1e-6f);
                }

                // QKV projections
                visionOps.Sgemm(ws.QkvImg, ws.NormedImg, bw.ImgAttnQkvWeight, numImgTokens, HiddenSize, 3 * HiddenSize);
                if (bw.ImgAttnQkvBias is not null)
                    imageOps.AddRowBroadcastInPlace(ws.QkvImg, bw.ImgAttnQkvBias, numImgTokens, 3 * HiddenSize);

                visionOps.Sgemm(ws.QkvTxt, ws.NormedTxt, bw.TxtAttnQkvWeight, numTextTokens, HiddenSize, 3 * HiddenSize);
                if (bw.TxtAttnQkvBias is not null)
                    imageOps.AddRowBroadcastInPlace(ws.QkvTxt, bw.TxtAttnQkvBias, numTextTokens, 3 * HiddenSize);

                // Unpack QKV
                visionOps.FluxUnpackQkv(ws.QkvImg, ws.Q, ws.K, ws.V, numImgTokens, HiddenSize, dstTokenOffset: 0);
                visionOps.FluxUnpackQkv(ws.QkvTxt, ws.Q, ws.K, ws.V, numTextTokens, HiddenSize, dstTokenOffset: numImgTokens);

                // QK-RMSNorm per-head
                if (bw.ImgAttnLnQ is not null && bw.ImgAttnLnK is not null)
                    visionOps.QKNorm(ws.Q, ws.K, bw.ImgAttnLnQ, bw.ImgAttnLnK, numImgTokens, NumHeads, HeadDim, eps: 1e-6f, startToken: 0);

                if (bw.TxtAttnLnQ is not null && bw.TxtAttnLnK is not null)
                    visionOps.QKNorm(ws.Q, ws.K, bw.TxtAttnLnQ, bw.TxtAttnLnK, numTextTokens, NumHeads, HeadDim, eps: 1e-6f, startToken: numImgTokens);

                if (b == DiagnosticStopBlockIndex && DiagnosticStopStage == "qkv")
                {
                    imageOps.EndBatch();
                    batchSuccess = true;
                    DiagnosticQOut = new float[totalTokens * HiddenSize];
                    DiagnosticKOut = new float[totalTokens * HiddenSize];
                    _backend.Download(ws.Q, DiagnosticQOut);
                    _backend.Download(ws.K, DiagnosticKOut);
                    return new float[OutChannels * latH * latW];
                }

                // Joint MultiHeadAttention
                imageOps.MultiHeadAttentionTiled(ws.AttnOut, ws.Q, ws.K, ws.V, totalTokens, totalTokens, NumHeads, HeadDim);

                if (b == DiagnosticStopBlockIndex && DiagnosticStopStage == "attn")
                {
                    imageOps.EndBatch();
                    batchSuccess = true;
                    DiagnosticAttnOut = new float[totalTokens * HiddenSize];
                    _backend.Download(ws.AttnOut, DiagnosticAttnOut);
                    return new float[OutChannels * latH * latW];
                }

                // Img attention projection & gate-residual
                visionOps.Sgemm(ws.OutImg, ws.AttnOut, bw.ImgAttnProjWeight, numImgTokens, HiddenSize, HiddenSize);
                if (bw.ImgAttnProjBias is not null)
                    imageOps.AddRowBroadcastInPlace(ws.OutImg, bw.ImgAttnProjBias, numImgTokens, HiddenSize);
                visionOps.ScaleGateAdd(xGpu, ws.OutImg, ws.ImgMod, numImgTokens, HiddenSize, gateOffset: 2 * HiddenSize);

                // Txt attention projection & gate-residual
                if (!bw.ContextPreOnly && bw.TxtAttnProjWeight is not null)
                {
                    visionOps.FluxSliceImg(ws.AttnOut, ws.NormedTxt, nTxt: numImgTokens, nImg: numTextTokens, dim: HiddenSize);
                    visionOps.Sgemm(ws.OutTxt, ws.NormedTxt, bw.TxtAttnProjWeight, numTextTokens, HiddenSize, HiddenSize);
                    if (bw.TxtAttnProjBias is not null)
                        imageOps.AddRowBroadcastInPlace(ws.OutTxt, bw.TxtAttnProjBias, numTextTokens, HiddenSize);
                    visionOps.ScaleGateAdd(cGpu, ws.OutTxt, ws.TxtMod, numTextTokens, HiddenSize, gateOffset: 2 * HiddenSize);
                }

                // Dual-attention (blocks 0..12)
                if (bw.DualAttn && !SkipDualAttnForDiagnostic)
                {
                    visionOps.Sgemm(ws.QkvImg, ws.NormedImg2, bw.ImgAttn2QkvWeight!, numImgTokens, HiddenSize, 3 * HiddenSize);
                    if (bw.ImgAttn2QkvBias is not null)
                        imageOps.AddRowBroadcastInPlace(ws.QkvImg, bw.ImgAttn2QkvBias, numImgTokens, 3 * HiddenSize);

                    visionOps.FluxUnpackQkv(ws.QkvImg, ws.Q, ws.K, ws.V, numImgTokens, HiddenSize, dstTokenOffset: 0);

                    if (bw.ImgAttn2LnQ is not null && bw.ImgAttn2LnK is not null)
                        visionOps.QKNorm(ws.Q, ws.K, bw.ImgAttn2LnQ, bw.ImgAttn2LnK, numImgTokens, NumHeads, HeadDim, eps: 1e-6f, startToken: 0);

                    imageOps.MultiHeadAttentionTiled(ws.AttnOut, ws.Q, ws.K, ws.V, numImgTokens, numImgTokens, NumHeads, HeadDim);

                    visionOps.Sgemm(ws.OutImg, ws.AttnOut, bw.ImgAttn2ProjWeight!, numImgTokens, HiddenSize, HiddenSize);
                    if (bw.ImgAttn2ProjBias is not null)
                        imageOps.AddRowBroadcastInPlace(ws.OutImg, bw.ImgAttn2ProjBias, numImgTokens, HiddenSize);
                    visionOps.ScaleGateAdd(xGpu, ws.OutImg, ws.ImgMod, numImgTokens, HiddenSize, gateOffset: 8 * HiddenSize);
                }

                // FeedForward (MLP)
                int mlpHidden = HiddenSize * 4;

                // Img MLP
                visionOps.AdaLNModulate(ws.NormedImg, xGpu, ws.ImgMod, numImgTokens, HiddenSize, shiftOffset: 3 * HiddenSize, scaleOffset: 4 * HiddenSize, isRmsNorm: false, eps: 1e-6f);
                visionOps.Sgemm(ws.MlpBuf, ws.NormedImg, bw.ImgMlp0Weight, numImgTokens, HiddenSize, mlpHidden);
                if (bw.ImgMlp0Bias is not null)
                    imageOps.AddRowBroadcastInPlace(ws.MlpBuf, bw.ImgMlp0Bias, numImgTokens, mlpHidden);
                visionOps.VisionGeluInPlace(ws.MlpBuf);
                visionOps.Sgemm(ws.OutImg, ws.MlpBuf, bw.ImgMlp2Weight, numImgTokens, mlpHidden, HiddenSize);
                if (bw.ImgMlp2Bias is not null)
                    imageOps.AddRowBroadcastInPlace(ws.OutImg, bw.ImgMlp2Bias, numImgTokens, HiddenSize);
                visionOps.ScaleGateAdd(xGpu, ws.OutImg, ws.ImgMod, numImgTokens, HiddenSize, gateOffset: 5 * HiddenSize);

                // Txt MLP
                if (!bw.ContextPreOnly && bw.TxtMlp0Weight is not null)
                {
                    visionOps.AdaLNModulate(ws.NormedTxt, cGpu, ws.TxtMod, numTextTokens, HiddenSize, shiftOffset: 3 * HiddenSize, scaleOffset: 4 * HiddenSize, isRmsNorm: false, eps: 1e-6f);
                    visionOps.Sgemm(ws.MlpBuf, ws.NormedTxt, bw.TxtMlp0Weight, numTextTokens, HiddenSize, mlpHidden);
                    if (bw.TxtMlp0Bias is not null)
                        imageOps.AddRowBroadcastInPlace(ws.MlpBuf, bw.TxtMlp0Bias, numTextTokens, mlpHidden);
                    visionOps.VisionGeluInPlace(ws.MlpBuf);
                    visionOps.Sgemm(ws.OutTxt, ws.MlpBuf, bw.TxtMlp2Weight!, numTextTokens, mlpHidden, HiddenSize);
                    if (bw.TxtMlp2Bias is not null)
                        imageOps.AddRowBroadcastInPlace(ws.OutTxt, bw.TxtMlp2Bias, numTextTokens, HiddenSize);
                    visionOps.ScaleGateAdd(cGpu, ws.OutTxt, ws.TxtMod, numTextTokens, HiddenSize, gateOffset: 5 * HiddenSize);
                }
            }

            // 5. Final Layer
            visionOps.Sgemm(ws.FinalMod, tVecGpu, gw.FinalModWeight, 1, HiddenSize, 2 * HiddenSize);
            imageOps.AddRowBroadcastInPlace(ws.FinalMod, gw.FinalModBias, 1, 2 * HiddenSize);

            visionOps.AdaLNModulate(ws.NormedImg, xGpu, ws.FinalMod, numImgTokens, HiddenSize, shiftOffset: 0, scaleOffset: HiddenSize, isRmsNorm: false, eps: 1e-6f);

            visionOps.Sgemm(ws.Unpatchified, ws.NormedImg, gw.FinalLinearWeight, numImgTokens, HiddenSize, outPatchDim);
            imageOps.AddRowBroadcastInPlace(ws.Unpatchified, gw.FinalLinearBias, numImgTokens, outPatchDim);

            imageOps.EndBatch();
            batchSuccess = true;

            var unpatchified = new float[numImgTokens * outPatchDim];
            _backend.Download(ws.Unpatchified, unpatchified);

            // 6. Unpatchify back to [1, 16, latH, latW]
            var outLatent = new float[OutChannels * latH * latW];
            for (int py = 0; py < imgH; py++)
            for (int px = 0; px < imgW; px++)
            {
                int tokenIdx = py * imgW + px;
                int srcBase = tokenIdx * outPatchDim;
                int idx = 0;

                for (int dy = 0; dy < p; dy++)
                for (int dx = 0; dx < p; dx++)
                for (int ch = 0; ch < OutChannels; ch++)
                {
                    int y = py * p + dy;
                    int xCoord = px * p + dx;
                    outLatent[ch * latH * latW + y * latW + xCoord] = unpatchified[srcBase + idx++];
                }
            }

            return outLatent;
        }
        finally
        {
            if (!batchSuccess)
            {
                try { imageOps.EndBatch(); } catch { }
            }
            if (xGpu is not null) _backend!.Free(xGpu);
            if (tVecGpu is not null) _backend!.Free(tVecGpu);
            if (cGpu is not null) _backend!.Free(cGpu);
            if (imgTokensGpu is not null) _backend!.Free(imgTokensGpu);
            if (sinEmbGpu is not null) _backend!.Free(sinEmbGpu);
            if (pooledYGpu is not null) _backend!.Free(pooledYGpu);
            if (tEmb0Gpu is not null) _backend!.Free(tEmb0Gpu);
            if (yEmb0Gpu is not null) _backend!.Free(yEmb0Gpu);
            if (yEmbGpu is not null) _backend!.Free(yEmbGpu);
        }
    }

    public float[] Forward(float[] latents, float timestep, float[] textContext, float[] pooledY, int latH, int latW, int numTextTokens)
    {
        if (_backend is not null && _backend is IVisionOpsBackend visionOps && _backend is IImageOpsBackend imageOps)
        {
            try
            {
                lock (this)
                {
                    return ForwardGpu(visionOps, imageOps, latents, timestep, textContext, pooledY, latH, latW, numTextTokens);
                }
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Console.WriteLine($"[MMDiT GPU Exception] {ex}");
                // Fall back to CPU if GPU encounters an unexpected issue
            }
        }
        int p = PatchSize;
        int imgH = latH / p;
        int imgW = latW / p;
        int numImgTokens = imgH * imgW;
        int totalTokens = numImgTokens + numTextTokens;
        int inPatchDim = InChannels * p * p;

        using var ws = new Workspace(totalTokens, numImgTokens, numTextTokens, HiddenSize, NumHeads);

        // 1. Patchify latents: [1, 16, latH, latW] -> [numImgTokens, inPatchDim]
        var imgTokens = new float[numImgTokens * inPatchDim];
        for (int py = 0; py < imgH; py++)
        for (int px = 0; px < imgW; px++)
        {
            int tokenIdx = py * imgW + px;
            int dstBase = tokenIdx * inPatchDim;
            int idx = 0;

            for (int ic = 0; ic < InChannels; ic++)
            for (int dy = 0; dy < p; dy++)
            for (int dx = 0; dx < p; dx++)
            {
                int iy = py * p + dy;
                int ix = px * p + dx;
                imgTokens[dstBase + idx++] = latents[ic * latH * latW + iy * latW + ix];
            }
        }

        // Linear x_embedder projection: inPatchDim -> HiddenSize
        var x = Lin("x_embedder.proj", imgTokens, numImgTokens, inPatchDim, HiddenSize);

        // Real `PatchEmbed.forward`: `return latent + pos_embed` -- a real, checkpoint-stored 2D
        // sincos positional embedding (`pos_embed`, real shape [1, pos_embed_max_size^2=147456,
        // HiddenSize] i.e. a 384x384 grid for this checkpoint's real `pos_embed_max_size=384`,
        // confirmed via list-tensors), CENTER-CROPPED to this generation's real `imgH x imgW` grid
        // (`top/left = (384 - height)//2`) and added elementwise to every patch token. This port
        // previously added NO positional embedding at all -- every patch token was
        // position-agnostic, which the joint attention alone cannot compensate for (attention has
        // no inherent notion of position), plausibly explaining a uniform/periodic-looking output
        // texture with no real spatial structure. Confirmed via direct source comparison
        // (embeddings.py's PatchEmbed.forward/cropped_pos_embed), not guessed.
        AddCroppedPosEmbed(x, numImgTokens, imgH, imgW);

        // 2. Project text context: ContextSize (4096) -> HiddenSize
        var c = Lin("context_embedder", textContext, numTextTokens, ContextSize, HiddenSize);

        // 3. Time + Pooled Embedding
        var tVec = ComputeTimeAndPooledEmbedding(timestep, pooledY);
        tVec.AsSpan().CopyTo(ws.TVecSilu.AsSpan(0, HiddenSize));
        DiffusionOps.SiluInPlace(ws.TVecSilu.AsSpan(0, HiddenSize));

        // 4. Joint MMDiT Transformer Blocks
        int cpuMaxBlock = MaxBlockIndexForDiagnostic ?? Depth - 1;
        for (int b = 0; b <= cpuMaxBlock; b++)
        {
            string blk = $"joint_blocks.{b}";

            // SD3.5-medium's first 13 of 24 blocks are "dual-attention" (real diffusers:
            // JointTransformerBlock(use_dual_attention=True) / SD35AdaLayerNormZeroX) -- an EXTRA
            // image-only self-attention pass alongside the normal joint attention. Detected via
            // real tensor presence (this block's own attn2.qkv.weight), not a hardcoded layer-index
            // list, matching this project's established convention. When present, x_block's
            // modulation is 9*HiddenSize (shift/scale/gate for msa, mlp, AND msa2) instead of 6;
            // confirmed via the real crash this pass surfaced (x_block.adaLN_modulation.1's real
            // weight buffer was 9*HiddenSize*HiddenSize, not the assumed 6*HiddenSize*HiddenSize).
            bool dualAttn = TryGetWeight($"{blk}.x_block.attn2.qkv.weight") is not null;
            int imgModChunks = dualAttn ? 9 : 6;

            // Real: the LAST block has context_pre_only=True (confirmed by this pass's own crash:
            // the real last block's context_block.adaLN_modulation.1 weight buffer is 2*HiddenSize
            // wide, not 6x) -- its context_block uses a plain AdaLayerNormContinuous (shift+scale
            // only, no gate) instead of AdaLayerNormZero, joint attention still runs normally using
            // that normed context (image tokens still attend to text), but the text stream's
            // attention output is then DISCARDED entirely (real: `encoder_hidden_states = None`) --
            // no gate/residual, no MLP, since nothing reads the text stream's value after the last
            // block anyway.
            bool contextPreOnly = b == Depth - 1;
            int txtModChunks = contextPreOnly ? 2 : 6;

            // Modulations. Real AdaLayerNormZero/AdaLayerNormZeroX/AdaLayerNormContinuous:
            // `emb = self.linear(self.silu(emb))` -- SiLU gates tVec BEFORE the modulation linear,
            // matching the real ".1" tensor-name suffix (nn.Sequential(SiLU(), Linear()), index 0
            // = the parameter-free SiLU, index 1 = the real Linear whose weights are what's
            // actually in the checkpoint).
            Lin($"{blk}.x_block.adaLN_modulation.1", ws.TVecSilu.AsSpan(0, HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 1, HiddenSize, imgModChunks * HiddenSize);
            Lin($"{blk}.context_block.adaLN_modulation.1", ws.TVecSilu.AsSpan(0, HiddenSize), ws.TxtMod.AsSpan(0, txtModChunks * HiddenSize), 1, HiddenSize, txtModChunks * HiddenSize);

            if (b == DiagnosticStopBlockIndex && DiagnosticStopStage == "mod")
            {
                DiagnosticImgModOut = ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize).ToArray();
                DiagnosticTxtModOut = ws.TxtMod.AsSpan(0, txtModChunks * HiddenSize).ToArray();
                return new float[OutChannels * latH * latW];
            }

            // ── Self/Joint Attention ────────────────────────────────────────
            ModulateNorm(x.AsSpan(0, numImgTokens * HiddenSize), ws.NormedImg.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 0, numImgTokens, HiddenSize);
            ModulateNorm(c.AsSpan(0, numTextTokens * HiddenSize), ws.NormedTxt.AsSpan(0, numTextTokens * HiddenSize), ws.TxtMod.AsSpan(0, txtModChunks * HiddenSize), 0, numTextTokens, HiddenSize);

            // Real SD35AdaLayerNormZeroX.forward computes BOTH norm_hidden_states (chunk 0/1, for
            // `attn`) AND norm_hidden_states2 (chunk 6/7, for `attn2`) from ONE shared
            // `self.norm(hidden_states)` call over the block's ORIGINAL, pre-attention `x` --
            // both are just different affine modulations of the same underlying LayerNorm output,
            // computed together before any attention/residual touches `x`. Must cache
            // norm_hidden_states2 here, NOT recompute it later at the attn2 call site: by then `x`
            // has already been mutated by the first attention's residual (below), so a fresh
            // ModulateNorm(x, ...) there would normalize the WRONG (post-residual) input -- a real
            // bug this port had (see docs/done/057-sd35-performance-handoff.md's open "does gate_msa2
            // really apply..." lead; the actual bug was WHICH input gets normalized, not the gate).
            if (dualAttn)
                ModulateNorm(x.AsSpan(0, numImgTokens * HiddenSize), ws.NormedImg2.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 6, numImgTokens, HiddenSize);

            // Real checkpoint (confirmed via list-tensors on both the safetensors and GGUF forms)
            // stores ONE fused qkv.weight [dim, 3*dim], not three separate qkv.0/1/2 matrices --
            // this had never been tested against a real checkpoint before (SD3 "has never actually
            // been run once", per docs/00-current-work.md), so this wrong assumption was never
            // caught. Real mmdit.py: `qkv = self.qkv(x)` then `.reshape(B,N,3,heads,head_dim)` --
            // a flat 3*dim output split into three contiguous dim-wide blocks [q|k|v], same
            // convention as FLUX's fused qkv.
            Lin($"{blk}.x_block.attn.qkv", ws.NormedImg.AsSpan(0, numImgTokens * HiddenSize), ws.QkvImg.AsSpan(0, numImgTokens * 3 * HiddenSize), numImgTokens, HiddenSize, 3 * HiddenSize);
            Lin($"{blk}.context_block.attn.qkv", ws.NormedTxt.AsSpan(0, numTextTokens * HiddenSize), ws.QkvTxt.AsSpan(0, numTextTokens * 3 * HiddenSize), numTextTokens, HiddenSize, 3 * HiddenSize);

            UnpackQkv(ws.QkvImg.AsSpan(0, numImgTokens * 3 * HiddenSize), ws.Q.AsSpan(0, totalTokens * HiddenSize), ws.K.AsSpan(0, totalTokens * HiddenSize), ws.V.AsSpan(0, totalTokens * HiddenSize), 0, numImgTokens, HiddenSize);
            UnpackQkv(ws.QkvTxt.AsSpan(0, numTextTokens * 3 * HiddenSize), ws.Q.AsSpan(0, totalTokens * HiddenSize), ws.K.AsSpan(0, totalTokens * HiddenSize), ws.V.AsSpan(0, totalTokens * HiddenSize), numImgTokens, numTextTokens, HiddenSize);

            // QK-RMSNorm (per-head, no bias): real checkpoint tensors attn.ln_q.weight/
            // attn.ln_k.weight [headDim] exist (confirmed via list-tensors) but were never read at
            // all previously -- a second real gap alongside the fused-QKV one above.
            ApplyHeadRmsNorm(ws.Q.AsSpan(0, numImgTokens * HiddenSize), $"{blk}.x_block.attn.ln_q", numImgTokens, NumHeads, HeadDim);
            ApplyHeadRmsNorm(ws.K.AsSpan(0, numImgTokens * HiddenSize), $"{blk}.x_block.attn.ln_k", numImgTokens, NumHeads, HeadDim);
            ApplyHeadRmsNorm(ws.Q.AsSpan(numImgTokens * HiddenSize, numTextTokens * HiddenSize), $"{blk}.context_block.attn.ln_q", numTextTokens, NumHeads, HeadDim);
            ApplyHeadRmsNorm(ws.K.AsSpan(numImgTokens * HiddenSize, numTextTokens * HiddenSize), $"{blk}.context_block.attn.ln_k", numTextTokens, NumHeads, HeadDim);

            if (b == DiagnosticStopBlockIndex && DiagnosticStopStage == "qkv")
            {
                DiagnosticQOut = ws.Q.AsSpan(0, totalTokens * HiddenSize).ToArray();
                DiagnosticKOut = ws.K.AsSpan(0, totalTokens * HiddenSize).ToArray();
                return new float[OutChannels * latH * latW];
            }

            JointMultiHeadAttention(ws.Q.AsSpan(0, totalTokens * HiddenSize), ws.K.AsSpan(0, totalTokens * HiddenSize), ws.V.AsSpan(0, totalTokens * HiddenSize), ws.AttnOut.AsSpan(0, totalTokens * HiddenSize), ws.Scores, totalTokens, HiddenSize, NumHeads, HeadDim);

            if (b == DiagnosticStopBlockIndex && DiagnosticStopStage == "attn")
            {
                DiagnosticAttnOut = ws.AttnOut.AsSpan(0, totalTokens * HiddenSize).ToArray();
                return new float[OutChannels * latH * latW];
            }

            var xAttn = ws.AttnOut.AsSpan(0, numImgTokens * HiddenSize);
            var cAttn = ws.AttnOut.AsSpan(numImgTokens * HiddenSize, numTextTokens * HiddenSize);

            Lin($"{blk}.x_block.attn.proj", xAttn, ws.OutImg.AsSpan(0, numImgTokens * HiddenSize), numImgTokens, HiddenSize, HiddenSize);
            ApplyGateAndResidual(x.AsSpan(0, numImgTokens * HiddenSize), ws.OutImg.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 2, numImgTokens, HiddenSize);

            // context_pre_only (last block): text stream's attention output is computed as part
            // of the joint attention (image tokens still attend to it) but then DISCARDED --
            // real: no gate/residual/proj is applied on the text side, no MLP, `encoder_hidden_
            // states = None` at the end of this block. txtMod only has 2 chunks (shift,scale) here
            // -- reading a gate chunk[2] would be out of bounds.
            if (!contextPreOnly)
            {
                Lin($"{blk}.context_block.attn.proj", cAttn, ws.OutTxt.AsSpan(0, numTextTokens * HiddenSize), numTextTokens, HiddenSize, HiddenSize);
                ApplyGateAndResidual(c.AsSpan(0, numTextTokens * HiddenSize), ws.OutTxt.AsSpan(0, numTextTokens * HiddenSize), ws.TxtMod.AsSpan(0, txtModChunks * HiddenSize), 2, numTextTokens, HiddenSize);
            }

            // ── Second, image-only self-attention (dual-attention blocks only) ──────────────
            // Real: `attn_output2 = self.attn2(hidden_states=norm_hidden_states2, ...)`, gated by
            // gate_msa2 and added as a SECOND residual on the image stream, AFTER the joint
            // attention's residual and BEFORE the MLP -- real attn2 has its own separate
            // qkv/proj/ln_q/ln_k weights and never sees the text tokens at all (image-only,
            // ordinary non-joint self-attention).
            if (dualAttn && !SkipDualAttnForDiagnostic)
            {
                Lin($"{blk}.x_block.attn2.qkv", ws.NormedImg2.AsSpan(0, numImgTokens * HiddenSize), ws.QkvImg.AsSpan(0, numImgTokens * 3 * HiddenSize), numImgTokens, HiddenSize, 3 * HiddenSize);
                UnpackQkv(ws.QkvImg.AsSpan(0, numImgTokens * 3 * HiddenSize), ws.Q.AsSpan(0, numImgTokens * HiddenSize), ws.K.AsSpan(0, numImgTokens * HiddenSize), ws.V.AsSpan(0, numImgTokens * HiddenSize), 0, numImgTokens, HiddenSize);
                ApplyHeadRmsNorm(ws.Q.AsSpan(0, numImgTokens * HiddenSize), $"{blk}.x_block.attn2.ln_q", numImgTokens, NumHeads, HeadDim);
                ApplyHeadRmsNorm(ws.K.AsSpan(0, numImgTokens * HiddenSize), $"{blk}.x_block.attn2.ln_k", numImgTokens, NumHeads, HeadDim);
                JointMultiHeadAttention(ws.Q.AsSpan(0, numImgTokens * HiddenSize), ws.K.AsSpan(0, numImgTokens * HiddenSize), ws.V.AsSpan(0, numImgTokens * HiddenSize), ws.AttnOut.AsSpan(0, numImgTokens * HiddenSize), ws.Scores, numImgTokens, HiddenSize, NumHeads, HeadDim);
                Lin($"{blk}.x_block.attn2.proj", ws.AttnOut.AsSpan(0, numImgTokens * HiddenSize), ws.OutImg.AsSpan(0, numImgTokens * HiddenSize), numImgTokens, HiddenSize, HiddenSize);
                ApplyGateAndResidual(x.AsSpan(0, numImgTokens * HiddenSize), ws.OutImg.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 8, numImgTokens, HiddenSize);
            }

            // ── FeedForward (MLP) ───────────────────────────────────────────
            ModulateNorm(x.AsSpan(0, numImgTokens * HiddenSize), ws.NormedImg.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 3, numImgTokens, HiddenSize);

            int mlpHidden = HiddenSize * 4;
            Lin($"{blk}.x_block.mlp.fc1", ws.NormedImg.AsSpan(0, numImgTokens * HiddenSize), ws.MlpBuf.AsSpan(0, numImgTokens * mlpHidden), numImgTokens, HiddenSize, mlpHidden);
            DiffusionOps.GeluInPlace(ws.MlpBuf.AsSpan(0, numImgTokens * mlpHidden));
            Lin($"{blk}.x_block.mlp.fc2", ws.MlpBuf.AsSpan(0, numImgTokens * mlpHidden), ws.OutImg.AsSpan(0, numImgTokens * HiddenSize), numImgTokens, mlpHidden, HiddenSize);
            ApplyGateAndResidual(x.AsSpan(0, numImgTokens * HiddenSize), ws.OutImg.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, imgModChunks * HiddenSize), 5, numImgTokens, HiddenSize);

            // Real: context_pre_only blocks apply no MLP to the text stream at all (it's discarded
            // right after attention above); txtMod has no chunk 3/4/5 to read here either.
            if (!contextPreOnly)
            {
                ModulateNorm(c.AsSpan(0, numTextTokens * HiddenSize), ws.NormedTxt.AsSpan(0, numTextTokens * HiddenSize), ws.TxtMod.AsSpan(0, txtModChunks * HiddenSize), 3, numTextTokens, HiddenSize);
                Lin($"{blk}.context_block.mlp.fc1", ws.NormedTxt.AsSpan(0, numTextTokens * HiddenSize), ws.MlpBuf.AsSpan(0, numTextTokens * mlpHidden), numTextTokens, HiddenSize, mlpHidden);
                DiffusionOps.GeluInPlace(ws.MlpBuf.AsSpan(0, numTextTokens * mlpHidden));
                Lin($"{blk}.context_block.mlp.fc2", ws.MlpBuf.AsSpan(0, numTextTokens * mlpHidden), ws.OutTxt.AsSpan(0, numTextTokens * HiddenSize), numTextTokens, mlpHidden, HiddenSize);
                ApplyGateAndResidual(c.AsSpan(0, numTextTokens * HiddenSize), ws.OutTxt.AsSpan(0, numTextTokens * HiddenSize), ws.TxtMod.AsSpan(0, txtModChunks * HiddenSize), 5, numTextTokens, HiddenSize);
            }
        }

        // 5. Final Layer: modulation + linear projection back to patch channels
        Lin("final_layer.adaLN_modulation.1", ws.TVecSilu.AsSpan(0, HiddenSize), ws.ImgMod.AsSpan(0, 2 * HiddenSize), 1, HiddenSize, 2 * HiddenSize);
        ModulateNorm(x.AsSpan(0, numImgTokens * HiddenSize), ws.NormedImg.AsSpan(0, numImgTokens * HiddenSize), ws.ImgMod.AsSpan(0, 2 * HiddenSize), 0, numImgTokens, HiddenSize);

        int outPatchDim = OutChannels * p * p;
        var unpatchified = new float[numImgTokens * outPatchDim];
        Lin("final_layer.linear", ws.NormedImg.AsSpan(0, numImgTokens * HiddenSize), unpatchified.AsSpan(), numImgTokens, HiddenSize, outPatchDim);

        // 6. Unpatchify back to [1, 16, latH, latW]
        //
        // Real diffusers `_unpatchify`: `x.reshape(B, h, w, p, p, c)` then
        // `einsum("nhwpqc->nchpwq")` -- the per-token flat vector is laid out as (dy=p, dx=q,
        // channel=c) with CHANNEL FASTEST-VARYING, the OPPOSITE convention from patchify's input
        // side above (which flattens as (channel, dy, dx), matching x_embedder's real Conv2d
        // weight layout [oc, ic, ky, kx]). These are two DIFFERENT weight matrices
        // (x_embedder.proj vs final_layer.linear) with genuinely different real flattening
        // conventions -- not symmetric. Getting this wrong scrambles which output channel/spatial
        // offset each of final_layer.linear's raw output values maps to, producing patch-sized
        // (not pixel-sized) color-blotch noise after VAE decode -- confirmed via direct comparison
        // against the real source, not guessed (CLAUDE.md rule 8).
        var outLatent = new float[OutChannels * latH * latW];
        for (int py = 0; py < imgH; py++)
        for (int px = 0; px < imgW; px++)
        {
            int tokenIdx = py * imgW + px;
            int srcBase = tokenIdx * outPatchDim;
            int idx = 0;

            for (int dy = 0; dy < p; dy++)
            for (int dx = 0; dx < p; dx++)
            for (int ch = 0; ch < OutChannels; ch++)
            {
                int y = py * p + dy;
                int xCoord = px * p + dx;
                outLatent[ch * latH * latW + y * latW + xCoord] = unpatchified[srcBase + idx++];
            }
        }

        return outLatent;
    }

    private static unsafe void ModulateNorm(ReadOnlySpan<float> tokens, Span<float> normed, ReadOnlySpan<float> modVec, int modIdxOffset, int numTokens, int dim)
    {
        // modVec contains shift [dim] and scale [dim] starting at modIdxOffset * dim
        int shiftOff = modIdxOffset * dim;
        int scaleOff = (modIdxOffset + 1) * dim;
        var shift = modVec.Slice(shiftOff, dim);
        var scale = modVec.Slice(scaleOff, dim);

        fixed (float* pTokens = tokens, pNormed = normed, pShift = shift, pScale = scale)
        {
            float* pTokLocal = pTokens;
            float* pNormLocal = pNormed;
            float* pShiftLocal = pShift;
            float* pScaleLocal = pScale;

            DiffusionParallel.For(0, numTokens, i =>
            {
                int off = i * dim;
                var inRow = new ReadOnlySpan<float>(pTokLocal + off, dim);
                var outRow = new Span<float>(pNormLocal + off, dim);

                float mean = TensorPrimitives.Sum(inRow) / dim;
                float sumSq = 0f;
                for (int d = 0; d < dim; d++)
                {
                    float diff = inRow[d] - mean;
                    sumSq += diff * diff;
                }
                float invStd = 1f / MathF.Sqrt(sumSq / dim + 1e-6f);

                for (int d = 0; d < dim; d++)
                {
                    float n = (inRow[d] - mean) * invStd;
                    outRow[d] = n * (1f + pScaleLocal[d]) + pShiftLocal[d];
                }
            });
        }
    }

    private static unsafe void ApplyGateAndResidual(Span<float> target, ReadOnlySpan<float> branch, ReadOnlySpan<float> modVec, int gateIdx, int numTokens, int dim)
    {
        int gateOff = gateIdx * dim;
        var gate = modVec.Slice(gateOff, dim);

        fixed (float* pT = target, pB = branch, pG = gate)
        {
            float* pTLocal = pT;
            float* pBLocal = pB;
            float* pGLocal = pG;

            DiffusionParallel.For(0, numTokens, i =>
            {
                int off = i * dim;
                var tSpan = new Span<float>(pTLocal + off, dim);
                var bSpan = new ReadOnlySpan<float>(pBLocal + off, dim);
                var gSpan = new ReadOnlySpan<float>(pGLocal, dim);
                TensorPrimitives.MultiplyAdd(bSpan, gSpan, tSpan, tSpan);
            });
        }
    }

    private static void JointMultiHeadAttention(
        ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, Span<float> output,
        float[] threadScores, int totalTokens, int dim, int nHeads, int headDim)
    {
        DiffusionOps.MultiHeadAttention(q, k, v, output, totalTokens, totalTokens, nHeads, headDim);
    }

    public void Dispose()
    {
        _residentGpuWeights?.Dispose();
        _residentGpuWorkspace?.Dispose();
        lock (_cachedCleanContextGpu)
        {
            foreach (var t in _cachedCleanContextGpu.Values) _backend?.Free(t);
            _cachedCleanContextGpu.Clear();
        }
        lock (_cachedCroppedPosEmbedGpu)
        {
            foreach (var t in _cachedCroppedPosEmbedGpu.Values) _backend?.Free(t);
            _cachedCroppedPosEmbedGpu.Clear();
        }
        if (_gpuWeights is not null)
        {
            lock (_gpuWeights)
            {
                foreach (var t in _gpuWeights.Values) _backend!.Free(t);
                _gpuWeights.Clear();
            }
        }
        _weightReader.Clear();
        _quantizedCache.Dispose();
        lock (_biasCache) _biasCache.Clear();
    }
}
