using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Z-Image Scalable Single-Stream DiT (S3-DiT) forward pass.
///
/// Architecture (30 layers + 2 refiners each):
///   x_embedder:       Linear(64, 3840)   — project image patches
///   cap_embedder:     [RMSNorm(2560) → Linear(2560, 3840)]  — project Qwen3 text features
///   t_embedder:       TimestepMLP → [256]   — timestep conditioning
///   context_refiner × 2:  transformer blocks (no modulation) on text tokens only
///   noise_refiner × 2:    transformer blocks (with modulation) on image tokens only
///   layers × 30:          single-stream blocks on [txt | img] concat with adaLN(256-dim)
///   final_layer:      AdaLN + Linear(3840, 64)  — project image patches back
///
/// Weight names follow diffusers naming (Tongyi-MAI/Z-Image-Turbo/transformer/).
/// Supports both single-file safetensors and multi-shard directories.
/// </summary>
public sealed class ZImageDiT : IDisposable
{
    private readonly IWeightLoader _st;
    private readonly ZImageParams _p;
    private readonly ZImageRoPE _rope;
    private readonly IComputeBackend? _backend;
    private readonly Dictionary<string, float[]> _cache = new(StringComparer.Ordinal);
    private bool _disposed;

    // ── RoPE freq cache (position IDs are constant across denoising steps) ──
    private int[]?   _cachedImgPosIds;
    private float[]? _cachedImgFreqs;
    private int[]?   _cachedTxtPosIds;
    private float[]? _cachedTxtFreqs;
    private float[]? _cachedCombinedFreqs;


    // Cached unit-scale / unit-gate arrays (unmodulated blocks use scale=1, gate=1)
    private float[]? _onesCache;

    // Per-block diagnostic hooks for CPU-vs-GPU bisection (docs/094 Phase 7).
    public Action<int, float[]>? OnMainBlockOutputCpu { get; set; }
    public Action<int, float[]>? OnMainBlockOutputGpu { get; set; }

    // Finer within-block debug hooks (docs/094 Phase 7 sub-block bisection, 2026-09-20): capture
    // the four modulation vectors, and the activation right after each sub-block's gated residual
    // add, so a divergence can be localized to modulation vs. attention vs. FFN within a single
    // block rather than only "somewhere in the whole block".
    public Action<float[], float[], float[], float[]>? OnModulationCpu { get; set; }
    public Action<float[]>? OnAfterAttnCpu { get; set; }

    /// <summary>Test-only entry point running the GPU-resident 30-block loop directly, for a
    /// real-scale bisection against <see cref="RunMainLayersCpuForTest"/>.</summary>
    public void RunMainLayersGpuForTest(float[] x, int nTok, float[] freqs, float[] adaln)
        => RunBlocks("layers", _p.NLayers, ref _mainOnGpu, x, nTok, freqs, adaln);

    /// <summary>Test-only entry point running the real CPU 30-block loop directly, with per-block
    /// capture, for a real-scale bisection against <see cref="RunMainLayersGpuForTest"/>.</summary>
    public void RunMainLayersCpuForTest(float[] x, int nTok, float[] freqs, float[] adaln)
    {
        for (int l = 0; l < _p.NLayers; l++)
        {
            ApplyBlock($"layers.{l}", x, nTok, freqs, adaln, true);
            OnMainBlockOutputCpu?.Invoke(l, (float[])x.Clone());
        }
    }

    private readonly QuantizedWeightCache _quantizedCache;
    private readonly Dictionary<string, float[]?> _biasCache = new(StringComparer.Ordinal);

    public ZImageDiT(IWeightLoader st, ZImageParams p, IComputeBackend? backend = null)
    {
        _st      = st;
        _p       = p;
        _rope    = new ZImageRoPE(p);
        _backend = backend;
        _quantizedCache = new QuantizedWeightCache(st, budgetBytes: 0);
    }

    // ── Main forward pass ─────────────────────────────────────────────────

    /// <summary>
    /// Run the S3-DiT forward pass for one denoising step.
    /// </summary>
    /// <param name="imgPatches">Noisy image patches [nImg, 64].</param>
    /// <param name="imgPosIds">Position IDs of the image tokens and their padding; positions beyond nImg get the learned x_pad_token.</param>
    /// <param name="txtEmbeds">Qwen3 text hidden states [nTxt, 2560].</param>
    /// <param name="txtPosIds">Position IDs of the text tokens and their padding; positions beyond nTxt get the learned cap_pad_token.</param>
    /// <param name="t">Fractional timestep in [0,1].</param>
    /// <returns>Predicted velocity (packed patches) [nImg, 64].</returns>
    public float[] Forward(
        float[] imgPatches, int[] imgPosIds,
        float[] txtEmbeds,  int[] txtPosIds,
        float t)
    {
        int nImgReal = imgPatches.Length / _p.PatchDim;
        int nTxtReal = txtEmbeds.Length / _p.CapFeatDim;
        int nImg = imgPosIds.Length / 3;
        int nTxt = txtPosIds.Length / 3;
        int dim  = _p.Dim;

        // ── 1. Embed ──────────────────────────────────────────────────────
        var imgHid = PadTokens(MatQ(imgPatches, nImgReal, _p.PatchDim, "x_embedder.weight", "x_embedder.bias", dim), nImgReal, nImg, "x_pad_token");
        var adaln  = TimestepEmbed(t);           // [256]

        // ── 2. Build per-group RoPE freqs (cached: pos IDs are constant across steps) ──
        // The combined table below is dropped here with either part: the pipeline is reused for pictures of other sizes and prompts.
        if (!ReferenceEquals(imgPosIds, _cachedImgPosIds))
        {
            _cachedCombinedFreqs = null;
            _cachedImgFreqs  = _rope.BuildFreqs(imgPosIds, nImg);
            _cachedImgPosIds = imgPosIds;
        }
        if (!ReferenceEquals(txtPosIds, _cachedTxtPosIds))
        {
            _cachedCombinedFreqs = null;
            _cachedTxtFreqs  = _rope.BuildFreqs(txtPosIds, nTxt);
            _cachedTxtPosIds = txtPosIds;
        }
        var imgFreqs = _cachedImgFreqs!;
        var txtFreqs = _cachedTxtFreqs!;

        // ── 3. Refine separately ──────────────────────────────────────────
        // Context refiner: 2 unmodulated blocks on text tokens with text RoPE. They see neither the picture nor the step, so once per prompt is enough.
        if (!ReferenceEquals(txtEmbeds, _refinedFor) || !ReferenceEquals(txtPosIds, _refinedPosIds))
        {
            _refinedText = PadTokens(EmbedCap(txtEmbeds, nTxtReal), nTxtReal, nTxt, "cap_pad_token");
            for (int r = 0; r < _p.NRefinerLayers; r++)
                ApplyBlock($"context_refiner.{r}", _refinedText, nTxt, txtFreqs, null, false);
            (_refinedFor, _refinedPosIds) = (txtEmbeds, txtPosIds);
        }
        var txtHid = _refinedText!;

        // Noise refiner: 2 modulated blocks on image tokens with image RoPE
        RunBlocks("noise_refiner", _p.NRefinerLayers, ref _refinerOnGpu, imgHid, nImg, imgFreqs, adaln);

        // ── 4. Concatenate + combined RoPE ────────────────────────────────
        // Reference order: [img, txt] — image tokens first, text tokens after.
        int nTotal = nImg + nTxt;
        var x = new float[nTotal * dim];
        Array.Copy(imgHid, 0, x, 0,         nImg * dim);
        Array.Copy(txtHid, 0, x, nImg * dim, nTxt * dim);

        // Build combined position IDs and RoPE freqs: [imgPos, txtPos]
        if (_cachedCombinedFreqs is null)
        {
            var combinedPos = new int[(nImg + nTxt) * 3];
            Array.Copy(imgPosIds, 0, combinedPos, 0,        nImg * 3);
            Array.Copy(txtPosIds, 0, combinedPos, nImg * 3, nTxt * 3);
            _cachedCombinedFreqs = _rope.BuildFreqs(combinedPos, nTotal);
        }
        var freqs = _cachedCombinedFreqs;

        // ── 4. 30 main transformer blocks ─────────────────────────────────
        RunBlocks("layers", _p.NLayers, ref _mainOnGpu, x, nTotal, freqs, adaln);

        // ── 5. Extract the real image tokens (they come first) and apply final layer
        var imgOut = new float[nImgReal * dim];
        Array.Copy(x, 0, imgOut, 0, nImgReal * dim);

        return FinalLayer(imgOut, nImgReal, adaln);
    }

    /// <summary>Extends embedded tokens to <paramref name="total"/> with a learned pad token (Z-Image pads text and image to multiples of 32).</summary>
    private float[] PadTokens(float[] hidden, int count, int total, string padTokenName)
    {
        if (total == count) return hidden;
        var pad = W(padTokenName);
        Array.Resize(ref hidden, total * _p.Dim);
        for (int i = count; i < total; i++)
            pad.AsSpan(0, _p.Dim).CopyTo(hidden.AsSpan(i * _p.Dim));
        return hidden;
    }

    // Refined text of the last prompt.
    private float[]? _refinedText, _refinedFor;
    private int[]? _refinedPosIds;

    /// <summary>One group of modulated blocks on the GPU: weights uploaded once, and buffers for one token count and RoPE table.</summary>
    private sealed class GpuBlocks(ZImageGpuWeights weights) : IDisposable
    {
        public readonly ZImageGpuWeights Weights = weights;
        public ZImageGpuWorkspace? Workspace;
        public float[]? Freqs;   // the table the workspace holds

        public void Dispose()
        {
            Workspace?.Dispose();
            Weights.Dispose();
        }
    }

    private GpuBlocks? _mainOnGpu, _refinerOnGpu;

    /// <summary>
    /// The blocks' modulation vectors on the device: adaLN_modulation.0(adaln) -> [4*dim] -> scaleMsa/gateMsa/scaleMlp/gateMlp, with
    /// tanh(gate) and 1+scale. No GPU op does tanh, so this small piece goes through the CPU, all blocks in one round trip.
    /// </summary>
    private sealed class GpuModulation : IDisposable
    {
        private readonly (CoreTensor ScaleMsa, CoreTensor GateMsa, CoreTensor ScaleMlp, CoreTensor GateMlp)[] _layers;

        public GpuModulation(IImageOpsBackend ops, ReadOnlySpan<ZImageGpuWeights.BlockWeights> blocks, CoreTensor adaln, int dim)
        {
            var raw = new CoreTensor[blocks.Length];
            ops.BeginBatch();
            try
            {
                for (int l = 0; l < raw.Length; l++)
                {
                    raw[l] = ops.Allocate(TensorShape.D2(1, 4 * dim));
                    ops.Sgemm(raw[l], adaln, blocks[l].AdaLnModW, 1, (int)adaln.ElementCount, 4 * dim);
                    ops.AddRowBroadcastInPlace(raw[l], blocks[l].AdaLnModB, 1, 4 * dim);
                }
            }
            finally { ops.EndBatch(); }

            _layers = new (CoreTensor, CoreTensor, CoreTensor, CoreTensor)[raw.Length];
            var host = new float[4 * dim];
            for (int l = 0; l < raw.Length; l++)
            {
                ops.Download(raw[l], host);
                raw[l].Dispose();
                // The CPU block computes RmsNorm(x) * norm1.weight * (1 + rawScale). AdaLNModulate has no learned gamma and computes
                // norm * (1 + s) + shift, so s must be norm1.weight * (1 + rawScale) - 1. Passing 1 + rawScale drops the weight and
                // counts the 1 twice, which a test with all-ones weights does not show.
                Scale(host.AsSpan(0, dim), blocks[l].AttnNorm1WHost);
                Gate(host.AsSpan(dim, dim));
                Scale(host.AsSpan(2 * dim, dim), blocks[l].FfnNorm1WHost);
                Gate(host.AsSpan(3 * dim, dim));
                _layers[l] = (Up(0), Up(1), Up(2), Up(3));
            }

            CoreTensor Up(int part) => ops.Upload(host.AsSpan(part * dim, dim), TensorShape.D1(dim), exact: true);
            static void Scale(Span<float> v, float[] gamma) { for (int i = 0; i < v.Length; i++) v[i] = gamma[i] * (v[i] + 1f) - 1f; }
            static void Gate(Span<float> v) { for (int i = 0; i < v.Length; i++) v[i] = MathF.Tanh(v[i]); }
        }

        public (CoreTensor ScaleMsa, CoreTensor GateMsa, CoreTensor ScaleMlp, CoreTensor GateMlp) this[int layer] => _layers[layer];

        public void Dispose()
        {
            foreach (var (a, b, c, d) in _layers) { a.Dispose(); b.Dispose(); c.Dispose(); d.Dispose(); }
        }
    }

    /// <summary>Runs modulated blocks in place, on the GPU when there is one and on the CPU otherwise or when the GPU fails.</summary>
    private void RunBlocks(string group, int count, ref GpuBlocks? onGpu, float[] x, int nTok, float[] freqs, float[] adaln)
    {
        if (_backend is IImageOpsBackend imageOps)
        {
            try
            {
                // Not through W: its cache would keep 22 GB of FP32 copies that nothing reads again.
                onGpu ??= new GpuBlocks(new ZImageGpuWeights(_backend, _st.ReadF32, count, _p.Dim, _p.HeadDim, _p.FfnHidden, _p.AdalnEmbedDim, _st.TryGetRaw, group));
                RunBlocksGpu(imageOps, onGpu, x, nTok, freqs, adaln);
                return;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Console.WriteLine($"[ZImage GPU Exception] {ex}");
            }
        }
        for (int l = 0; l < count; l++)
            ApplyBlock($"{group}.{l}", x, nTok, freqs, adaln, true);
    }

    private void RunBlocksGpu(IImageOpsBackend imageOps, GpuBlocks blocks, float[] x, int nTok, float[] freqs, float[] adaln)
    {
        int dim = _p.Dim, headDim = _p.HeadDim, halfHead = headDim / 2;

        // The caller keeps one table per picture size and prompt, so the same array means the same size and positions.
        if (!ReferenceEquals(blocks.Freqs, freqs))
        {
            var ropeCos = new float[nTok * halfHead];
            var ropeSin = new float[nTok * halfHead];
            for (int i = 0; i < nTok * halfHead; i++)
            {
                ropeCos[i] = freqs[i * 2];
                ropeSin[i] = freqs[i * 2 + 1];
            }
            blocks.Workspace?.Dispose();
            blocks.Workspace = new ZImageGpuWorkspace(_backend!, nTok, dim, _p.FfnHidden, ropeCos, ropeSin, headDim);
            blocks.Freqs = freqs;
        }

        var ws = blocks.Workspace!;
        using var xGpu = _backend!.Upload(x, TensorShape.D2(nTok, dim), exact: true);
        imageOps.ScaleInPlace(ws.X, 0f);
        _backend.AddInPlace(ws.X, xGpu);
        using var adalnGpu = _backend.Upload(adaln, TensorShape.D2(1, _p.AdalnEmbedDim), exact: true);

        // Every block's modulation comes from the same vector, so one submission covers them all: per block it cost three waits on the device.
        using var modulation = new GpuModulation(imageOps, blocks.Weights.Layers, adalnGpu, dim);
        for (int l = 0; l < blocks.Weights.Layers.Length; l++)
        {
            ApplyBlockGpu(blocks.Weights.Layers[l], ws, nTok, modulation, l, imageOps);
            if (OnMainBlockOutputGpu != null && blocks == _mainOnGpu)
            {
                var hostX = new float[nTok * dim];
                _backend.Download(ws.X, hostX);
                OnMainBlockOutputGpu(l, hostX);
            }
        }

        _backend.Download(ws.X, x);
    }

    // ── Embedding helpers ─────────────────────────────────────────────────

    private float[] EmbedCap(float[] txtFeats, int nTxt)
    {
        var normed = new float[txtFeats.Length];
        var normW  = W("cap_embedder.0.weight");
        for (int i = 0; i < nTxt; i++)
        {
            int off = i * _p.CapFeatDim;
            DiffusionOps.RmsNorm(txtFeats, off, _p.CapFeatDim, normW, _p.NormEps, normed, off);
        }
        return MatQ(normed, nTxt, _p.CapFeatDim, "cap_embedder.1.weight", "cap_embedder.1.bias", _p.Dim);
    }

    private float[] TimestepEmbed(float t)
    {
        // Reference convention: t_model=0 at pure noise, t_model=1 at clean image.
        // Our scheduler sigma=t: t=1 at noise, t=0 at clean.
        // So t_model = 1 - t.
        float tScaled = (1f - t) * _p.TScale;
        int   freqDim = 256;
        // Z-Image's TimestepEmbedder is cat([cos, sin]) — flipSinToCos must be explicit since the
        // shared helper's default changed to [sin, cos] after 235fab2 (silently broke Z-Image).
        var   sinEmb  = DiffusionOps.SinusoidalTimestepEmbedding(tScaled, freqDim, flipSinToCos: true);
        var h = MatQ(sinEmb, 1, freqDim, "t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias", 1024);
        DiffusionOps.SiLUInPlace(h);
        return MatQ(h, 1, 1024, "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias", _p.AdalnEmbedDim);
    }

    // ── Block implementation ───────────────────────────────────────────────

    /// <summary>Test-only entry point exposing one CPU block's in-place output directly, for a
    /// real GPU-vs-CPU parity check (mirrors F5TTS's/Parler's own "ForTest" accessor pattern).</summary>
    public void ApplyBlockForTest(string prefix, float[] x, int nTok, float[]? freqs, float[]? adaln, bool modulated) =>
        ApplyBlock(prefix, x, nTok, freqs, adaln, modulated);

    private void ApplyBlock(string prefix, float[] x, int nTok,
                            float[]? freqs, float[]? adaln, bool modulated)
    {
        int dim = _p.Dim;

        float[] scaleMsa, gateMsa, scaleMlp, gateMlp;
        if (modulated)
        {
            // adaLN_modulation: Linear(256, 4*dim) + bias → 4 vectors each [dim]
            var mod = MatQ(adaln!, 1, _p.AdalnEmbedDim,
                           $"{prefix}.adaLN_modulation.0.weight",
                           $"{prefix}.adaLN_modulation.0.bias",
                           4 * dim);
            scaleMsa = mod.AsSpan(0,       dim).ToArray();
            gateMsa  = mod.AsSpan(dim,     dim).ToArray();
            scaleMlp = mod.AsSpan(2 * dim, dim).ToArray();
            gateMlp  = mod.AsSpan(3 * dim, dim).ToArray();
            TensorPrimitives.Tanh(gateMsa.AsSpan(), gateMsa.AsSpan());
            TensorPrimitives.Tanh(gateMlp.AsSpan(), gateMlp.AsSpan());
            TensorPrimitives.Add(scaleMsa.AsSpan(), 1f, scaleMsa.AsSpan());
            TensorPrimitives.Add(scaleMlp.AsSpan(), 1f, scaleMlp.AsSpan());
        }
        else
        {
            var ones = _onesCache ??= Ones(dim);
            scaleMsa = scaleMlp = ones;
            gateMsa  = gateMlp  = ones;
        }

        OnModulationCpu?.Invoke((float[])scaleMsa.Clone(), (float[])gateMsa.Clone(), (float[])scaleMlp.Clone(), (float[])gateMlp.Clone());

        // ── Attention sub-block ───────────────────────────────────────────
        var normW1  = W($"{prefix}.attention_norm1.weight");
        var attnBuf = ArrayPool<float>.Shared.Rent(nTok * dim);
        float[] attnOut;
        try
        {
            DiffusionParallel.For(0, nTok, t =>
            {
                int off = t * dim;
                DiffusionOps.RmsNorm(x, off, dim, normW1, _p.NormEps, attnBuf, off);
                TensorPrimitives.Multiply(attnBuf.AsSpan(off, dim), scaleMsa, attnBuf.AsSpan(off, dim));
            });
            attnOut = SelfAttention(prefix, attnBuf, nTok, freqs);
        }
        finally { ArrayPool<float>.Shared.Return(attnBuf); }

        var normW2 = W($"{prefix}.attention_norm2.weight");
        DiffusionParallel.For(0, nTok, t =>
        {
            int off = t * dim;
            DiffusionOps.RmsNorm(attnOut, off, dim, normW2, _p.NormEps, attnOut, off);
            TensorPrimitives.MultiplyAdd<float>(attnOut.AsSpan(off, dim), gateMsa,
                                                x.AsSpan(off, dim), x.AsSpan(off, dim));
        });
        OnAfterAttnCpu?.Invoke((float[])x.Clone());

        // ── FFN sub-block ─────────────────────────────────────────────────
        var normW3  = W($"{prefix}.ffn_norm1.weight");
        var ffnBuf  = ArrayPool<float>.Shared.Rent(nTok * dim);
        float[] gate, up, ffnOut;
        try
        {
            DiffusionParallel.For(0, nTok, t =>
            {
                int off = t * dim;
                DiffusionOps.RmsNorm(x, off, dim, normW3, _p.NormEps, ffnBuf, off);
                TensorPrimitives.Multiply(ffnBuf.AsSpan(off, dim), scaleMlp, ffnBuf.AsSpan(off, dim));
            });

            // SiLU-gated FFN: w2(silu(w1(x)) * w3(x))
            gate   = MatQ(ffnBuf, nTok, dim, $"{prefix}.feed_forward.w1.weight", _p.FfnHidden);
            up     = MatQ(ffnBuf, nTok, dim, $"{prefix}.feed_forward.w3.weight", _p.FfnHidden);
        }
        finally { ArrayPool<float>.Shared.Return(ffnBuf); }

        DiffusionOps.SiluInPlace(gate.AsSpan());
        TensorPrimitives.Multiply(gate.AsSpan(), up.AsSpan(), gate.AsSpan());
        ffnOut = MatQ(gate, nTok, _p.FfnHidden, $"{prefix}.feed_forward.w2.weight", dim);

        var normW4 = W($"{prefix}.ffn_norm2.weight");
        DiffusionParallel.For(0, nTok, t =>
        {
            int off = t * dim;
            DiffusionOps.RmsNorm(ffnOut, off, dim, normW4, _p.NormEps, ffnOut, off);
            TensorPrimitives.MultiplyAdd<float>(ffnOut.AsSpan(off, dim), gateMlp,
                                                x.AsSpan(off, dim), x.AsSpan(off, dim));
        });
    }

    /// <summary>
    /// GPU-resident equivalent of <see cref="ApplyBlock"/> for the `modulated=true` case only
    /// (the 30 main `layers.N` blocks — the dominant cost; `context_refiner`/`noise_refiner` are
    /// a real, separate follow-up, see docs/075's own scoping note). Every op dispatched on
    /// <paramref name="imageOps"/> against <paramref name="ws"/>'s preallocated device buffers and
    /// <paramref name="bw"/>'s persistent VRAM-resident weights. This is a real "sandwich norm"
    /// structure (RMSNorm both before AND after each sub-block, unlike FLUX/Wan/F5's pre-norm-only
    /// convention) — see this method's own step comments for exactly how each piece is composed
    /// from existing, already-proven GPU kernels (no new shaders needed except `SiLuMul`, already
    /// existed on `VulkanBackend` but was newly exposed on the interface for this work).
    /// The whole block goes to the GPU as one submission.
    /// </summary>
    public void ApplyBlockGpu(ZImageGpuWeights.BlockWeights bw, ZImageGpuWorkspace ws, int nTok, Core.Tensor adalnGpu, Core.IImageOpsBackend imageOps)
    {
        using var modulation = new GpuModulation(imageOps, [bw], adalnGpu, _p.Dim);
        ApplyBlockGpu(bw, ws, nTok, modulation, 0, imageOps);
    }

    private void ApplyBlockGpu(ZImageGpuWeights.BlockWeights bw, ZImageGpuWorkspace ws, int nTok, GpuModulation modulation, int layer, Core.IImageOpsBackend imageOps)
    {
        var (scaleMsaGpu, gateMsaGpu, scaleMlpGpu, gateMlpGpu) = modulation[layer];
        var visionOps = (Core.IVisionOpsBackend)imageOps;
        int dim = _p.Dim;
        int nHeads = _p.NHeads;
        int headDim = _p.HeadDim;
        int ffnHidden = _p.FfnHidden;

        // 1. Attention sub-block: pre-norm+scale (RMSNorm, zero shift -- Z-Image has none) ->
        // fused QKV -> per-HEAD QK-norm (reusing RmsNormBatched by reinterpreting the [t,dim]
        // buffer as [t*nHeads,headDim] rows -- Z-Image's real QK-norm scope is per-head, NOT
        // Wan's full-row convention, confirmed via ApplyPerHeadRmsNorm's own CPU implementation)
        // -> RoPE (Flux2DRoPE, applies to ALL heads uniformly, matching Z-Image's own convention,
        // no partial-head quirk like F5) -> attention -> O-proj -> POST-norm (RMSNorm on the raw
        // branch output) -> gated residual.
        imageOps.BeginBatch();
        try
        {
            DiffusionOps.TsMark(imageOps, "start");
            visionOps.AdaLNModulate(ws.Normed, ws.X, ws.Zeros, scaleMsaGpu, nTok, dim, isRmsNorm: true, eps: _p.NormEps);
            imageOps.Sgemm(ws.Qkv, ws.Normed, bw.QkvW, nTok, dim, 3 * dim);
            DiffusionOps.TsMark(imageOps, "qkv");

            // Split fused QKV into separate Q/K/V buffers -- reuse FLUX's own existing kernel
            // (real, already-proven op, exactly this shape: [nTok,3*dim] -> three [nTok,dim]).
            visionOps.FluxUnpackQkv(ws.Qkv, ws.Q, ws.K, ws.V, nTok, dim, dstTokenOffset: 0);

            // Per-head QK-norm: reinterpret [nTok,dim] as [nTok*nHeads,headDim] rows -- the SAME
            // real gamma[headDim] is shared across all heads/tokens (matches ApplyPerHeadRmsNorm's
            // own single [headDim]-wide weight, not a per-head-distinct one).
            visionOps.RmsNormBatched(ws.Q, ws.Q, bw.QNormW, headDim, nTok * nHeads, eps: _p.NormEps);
            visionOps.RmsNormBatched(ws.K, ws.K, bw.KNormW, headDim, nTok * nHeads, eps: _p.NormEps);

            visionOps.Flux2DRoPE(ws.Q, ws.K, ws.RopeCos, ws.RopeSin, startToken: 0, tokenCount: nTok, numHeads: nHeads, headDim: headDim);
            DiffusionOps.TsMark(imageOps, "split+norm+rope");

            imageOps.MultiHeadAttentionTiled(ws.AttnOut, ws.Q, ws.K, ws.V, nTok, nTok, nHeads, headDim);
            DiffusionOps.TsMark(imageOps, "attention");
            imageOps.Sgemm(ws.AttnProj, ws.AttnOut, bw.OutW, nTok, dim, dim);
            DiffusionOps.TsMark(imageOps, "out");

            visionOps.RmsNormBatched(ws.AttnProj, ws.AttnProj, bw.AttnNorm2W, dim, nTok, eps: _p.NormEps);
            visionOps.ScaleGateAdd(ws.X, ws.AttnProj, gateMsaGpu, nTok, dim);

            // 2. FFN sub-block: same sandwich pattern. w2(silu(w1(x)) * w3(x)) -- SiLU-gated, NOT
            // GELU-gated (F5/CosyVoice3's own convention does not apply here).
            visionOps.AdaLNModulate(ws.Normed, ws.X, ws.Zeros, scaleMlpGpu, nTok, dim, isRmsNorm: true, eps: _p.NormEps);
            imageOps.Sgemm(ws.FfnGate, ws.Normed, bw.W1, nTok, dim, ffnHidden);
            imageOps.Sgemm(ws.FfnUp, ws.Normed, bw.W3, nTok, dim, ffnHidden);
            DiffusionOps.TsMark(imageOps, "w1+w3");
            imageOps.SiLuMul(ws.FfnGate, ws.FfnUp);
            imageOps.Sgemm(ws.FfnOut, ws.FfnGate, bw.W2, nTok, ffnHidden, dim);
            DiffusionOps.TsMark(imageOps, "silu+w2");

            visionOps.RmsNormBatched(ws.FfnOut, ws.FfnOut, bw.FfnNorm2W, dim, nTok, eps: _p.NormEps);
            visionOps.ScaleGateAdd(ws.X, ws.FfnOut, gateMlpGpu, nTok, dim);
            DiffusionOps.TsMark(imageOps, "norm+add");
        }
        finally { imageOps.EndBatch(); }
    }

    // ── Self-attention ────────────────────────────────────────────────────

    private float[] SelfAttention(string prefix, float[] x, int nTok, float[]? freqs)
    {
        int dim     = _p.Dim;
        int nHeads  = _p.NHeads;
        int headDim = _p.HeadDim;

        // Fused QKV: [nTok, 3*dim] — split into separate q, k, v in parallel
        var qkv = MatQ(x, nTok, dim, $"{prefix}.attention.qkv.weight", 3 * dim);
        var q = new float[nTok * dim];
        var k = new float[nTok * dim];
        var v = new float[nTok * dim];
        DiffusionParallel.For(0, nTok, tok =>
        {
            int srcOff = tok * 3 * dim;
            int dstOff = tok * dim;
            qkv.AsSpan(srcOff,           dim).CopyTo(q.AsSpan(dstOff));
            qkv.AsSpan(srcOff + dim,     dim).CopyTo(k.AsSpan(dstOff));
            qkv.AsSpan(srcOff + 2 * dim, dim).CopyTo(v.AsSpan(dstOff));
        });

        // Per-head QK norm
        var qNormW = W($"{prefix}.attention.q_norm.weight");
        var kNormW = W($"{prefix}.attention.k_norm.weight");
        ApplyPerHeadRmsNorm(q, nTok, nHeads, headDim, qNormW);
        ApplyPerHeadRmsNorm(k, nTok, nHeads, headDim, kNormW);

        if (freqs != null)
        {
            _rope.Apply(q, nTok, nHeads, freqs);
            _rope.Apply(k, nTok, nHeads, freqs);
        }

        // Shared tiled kernel: verified numerically identical (max |diff| ~1e-6) to a per-head reference
        // loop on Z-Image shapes, and faster at 256-512px without an nHeads*nTok^2 score buffer.
        var attn = new float[nTok * dim];
        Wan.WanAttention.TiledMultiHeadAttention(q, k, v, attn.AsSpan(), nTok, nTok, nHeads, headDim);

        return MatQ(attn, nTok, dim, $"{prefix}.attention.out.weight", dim);
    }

    private static void ApplyPerHeadRmsNorm(float[] x, int nTok, int nHeads, int headDim,
                                            float[] normW)
    {
        float eps = 1e-5f;
        var   wSp = normW.AsSpan(0, headDim);
        for (int t = 0; t < nTok; t++)
        for (int h = 0; h < nHeads; h++)
        {
            var row  = x.AsSpan((t * nHeads + h) * headDim, headDim);
            float ss = TensorPrimitives.Dot<float>(row, row);
            float r  = 1f / MathF.Sqrt(ss / headDim + eps);
            TensorPrimitives.Multiply(row, wSp, row);
            TensorPrimitives.Multiply(row, r,   row);
        }
    }

    // ── Final layer ───────────────────────────────────────────────────────

    private float[] FinalLayer(float[] imgHid, int nImg, float[] adaln)
    {
        int dim    = _p.Dim;
        int outDim = _p.PatchDim;  // 64
        string fl  = "final_layer";

        // adaLN_modulation: SiLU(adaln) → Linear(256, dim) + bias → scale
        var adaln_silu = ArrayPool<float>.Shared.Rent(_p.AdalnEmbedDim);
        try
        {
            adaln.AsSpan(0, _p.AdalnEmbedDim).CopyTo(adaln_silu.AsSpan(0, _p.AdalnEmbedDim));
            DiffusionOps.SiluInPlace(adaln_silu.AsSpan(0, _p.AdalnEmbedDim));
            var scale = MatQ(adaln_silu, 1, _p.AdalnEmbedDim,
                             $"{fl}.adaLN_modulation.1.weight",
                             $"{fl}.adaLN_modulation.1.bias", dim);
            TensorPrimitives.Add(scale.AsSpan(), 1f, scale.AsSpan()); // scale = 1 + scale

            // LayerNorm (elementwise_affine=False) + scale
            var normed = new float[nImg * dim];
            for (int t = 0; t < nImg; t++)
            {
                var row = imgHid.AsSpan(t * dim, dim);
                float mean = TensorPrimitives.Sum(row) / dim;
                TensorPrimitives.Subtract(row, mean, row);
                float varr = TensorPrimitives.Dot<float>(row, row) / dim;
                float rstd = 1f / MathF.Sqrt(varr + 1e-6f);
                var dst = normed.AsSpan(t * dim, dim);
                TensorPrimitives.Multiply(row, rstd,  dst);
                TensorPrimitives.Multiply(dst, scale, dst);
            }

            return MatQ(normed, nImg, dim, $"{fl}.linear.weight", $"{fl}.linear.bias", outDim);
        }
        finally { ArrayPool<float>.Shared.Return(adaln_silu); }
    }

    // ── Weight and matmul helpers ─────────────────────────────────────────

    /// <summary>
    /// Product with a named weight on the CPU. With a GPU only the small layers around the blocks and the prompt's own blocks come here:
    /// sending one layer at a time there and back costs more than it saves.
    /// </summary>
    private float[] MatQ(float[] x, int n, int inDim, string wName, int outDim, string? bName = null)
    {
        // Measured 2026-12-23 on this model's tensors, 1056 tokens: Q4_0 315 -> 67 ms, Q5_K 415 -> 44 ms, Q8_0 107 -> 77 ms against the
        // int8 product used until then, and exact. So are products of a few rows (the time modulation) since 2026-12-25: rounding their
        // inputs to 8 bits moved the result of a step by 0.35%.
        var result = _quantizedCache.Linear(wName, x, ReadOnlySpan<float>.Empty, n, inDim, outDim, allowQ8: false);

        if (bName is not null)
        {
            float[]? bias;
            lock (_biasCache)
            {
                if (!_biasCache.TryGetValue(bName, out bias))
                {
                    bias = _st.ReadF32(bName);
                    _biasCache[bName] = bias;
                }
            }
            if (bias is not null)
            {
                for (int b = 0; b < n; b++)
                    TensorPrimitives.Add(result.AsSpan(b * outDim, outDim),
                                         bias.AsSpan(), result.AsSpan(b * outDim, outDim));
            }
        }

        return result;
    }

    private float[] MatQ(float[] x, int n, int inDim, string wName, string bName, int outDim)
        => MatQ(x, n, inDim, wName, outDim, bName);

    /// <summary>Read and cache a small weight (norm weights, q/k-norm weights).</summary>
    private float[] W(string name)
    {
        if (_cache.TryGetValue(name, out var c)) return c;
        var v = _st.ReadF32(name);
        _cache[name] = v;
        return v;
    }

    private static float[] Ones(int dim)
    {
        var v = new float[dim];
        v.AsSpan().Fill(1f);
        return v;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _mainOnGpu?.Dispose();
            _refinerOnGpu?.Dispose();
            _cache.Clear();
            lock (_biasCache) _biasCache.Clear();
            _quantizedCache.Dispose();
            _st.Dispose();
        }
    }
}
