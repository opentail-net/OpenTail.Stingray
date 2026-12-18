
using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// 3D Causal Spatio-Temporal VAE Decoder for Wan 2.1 Video Generation.
///
/// <para><b>Rewritten against the real reference</b> (per CLAUDE.md rule 8) after the previous
/// version was found to assume HuggingFace `diffusers`-renamed tensor keys
/// (`decoder.conv_in`, `decoder.mid_block.resnets.N`, `decoder.up_blocks.N`, separate
/// `to_q`/`to_k`/`to_v` convs, a custom "DupUp3D" duplicate-based upsample) that do not exist in
/// the real, downloaded `Wan2.1_VAE.safetensors` checkpoint at all -- confirmed by direct
/// inspection of the real file's tensor names/shapes, and cross-checked against BOTH the real
/// `examples/stable-diffusion.cpp/src/model/vae/wan_vae.hpp` (loads the checkpoint's own,
/// un-renamed key names directly) and `examples/diffusers/.../autoencoder_kl_wan.py`'s
/// `WanDecoder3d`/`WanResidualBlock`/`WanAttentionBlock`/`WanResample` (the pure-PyTorch math,
/// clearer than the GGML version's streaming-cache bookkeeping). Real keys: `decoder.conv1`
/// (init conv), `decoder.middle.0/1/2` (ResidualBlock, AttentionBlock, ResidualBlock),
/// `decoder.upsamples.0..14` (a FLAT, sequentially-indexed list mixing ResidualBlocks and
/// Resample blocks -- not the nested per-stage indexing the old code assumed), `decoder.head.0/2`
/// (final RMSNorm + output conv). Real channel progression for this checkpoint (dim=96,
/// dim_mult=[1,2,4,4], z_dim=16): 384 -&gt; 384 -&gt; 384 -&gt; 192 -&gt; 96, confirmed directly against
/// the real file's tensor shapes at every stage.</para>
///
/// <para><b>Known, documented scope limit</b>: the real reference's temporal 2x upsampling
/// (`WanResample`'s "upsample3d" mode) only fires when a PREVIOUS latent frame's causal-conv
/// cache is available (`feat_cache[idx] is not None`) -- on the very first frame of any decode,
/// that cache is empty and the temporal doubling is skipped entirely (confirmed directly in
/// `WanResample.forward`: the whole doubling branch is gated behind `if feat_cache[idx] is None:
/// feat_cache[idx] = "Rep"; return` with no temporal change to `x`). This port processes each
/// latent frame independently (no cross-frame cache), which is therefore BIT-EXACT for the
/// single-frame (image) case this pipeline currently exercises, but does NOT yet reproduce the
/// real cross-frame temporal upsampling for `t &gt; 1` (multi-frame video) -- that would produce
/// `t` output frames per input latent frame instead of the real `(t-1)*4+1` total, a real,
/// flagged gap for actual video generation, not a silent approximation.</para>
///
/// Reference: `autoencoder_kl_wan.WanDecoder3d` (`examples/diffusers`), `wan_vae.hpp`'s
/// `Decoder3d` (`examples/stable-diffusion.cpp`).
/// </summary>
public sealed class WanVaeDecoder3D : IDisposable
{
    private readonly IWeightLoader? _weights;
    private readonly IComputeBackend? _backend;
    private readonly Dictionary<string, float[]> _weightCache = new(StringComparer.Ordinal);
    private bool _disposed;

    public const int LatentChannels = 16;
    public const int TemporalScale = 4;
    public const int SpatialScale = 8;

    // Real per-checkpoint channel progression (dim=96, dim_mult=[1,2,4,4]): dims[0] = 4*96 = 384,
    // then dim*mult reversed = [384,384,192,96] -- confirmed against the real file's tensor
    // shapes at every stage (decoder.conv1 -> 384, decoder.upsamples.{11}.resample.1 -> 96, etc).
    private static readonly int[] Dims = [384, 384, 384, 192, 96];
    private static readonly bool[] TemporalUpsample = [true, true, false];

    // Real, published per-channel latent normalization constants (google/Wan2.1's own
    // AutoencoderKLWan config defaults) -- NOT a single scalar, confirmed against the real
    // `latents = latents / latents_std + latents_mean` in pipeline_wan.py.
    private static readonly float[] LatentsMean =
    [
        -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
        0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f,
    ];
    private static readonly float[] LatentsStd =
    [
        2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
    ];

    public WanVaeDecoder3D(IWeightLoader? weights = null, IComputeBackend? backend = null)
    {
        _weights = weights;
        _backend = backend;
    }

    /// <summary>
    /// Decodes a 3D video latent tensor into full RGB video frames. See this class's doc comment
    /// for the real per-frame (no cross-frame cache) scope limit for t &gt; 1.
    /// </summary>
    /// <param name="latent">Flattened latent array of shape [C=16, T, latH, latW].</param>
    /// <param name="t">Number of latent frames (T).</param>
    /// <param name="latH">Latent height (H / 8).</param>
    /// <param name="latW">Latent width (W / 8).</param>
    /// <returns>List of RGB frame arrays, each of shape [3 * (latH*8) * (latW*8)].</returns>
    public List<float[]> Decode(float[] latent, int t, int latH, int latW)
    {
        const int c = LatentChannels;
        if (latent.Length != c * t * latH * latW)
            throw new ArgumentException($"Latent size mismatch: expected {c * t * latH * latW}, got {latent.Length}");

        // 1. Real per-channel un-normalization: z = latent * latents_std + latents_mean.
        var z = new float[latent.Length];
        int spatial = latH * latW;
        for (int ch = 0; ch < c; ch++)
        {
            float mean = LatentsMean[ch], std = LatentsStd[ch];
            for (int ti = 0; ti < t; ti++)
            {
                int off = (ch * t + ti) * spatial;
                for (int s = 0; s < spatial; s++)
                    z[off + s] = latent[off + s] * std + mean;
            }
        }

        // 2. post_quant_conv (real key "conv2", kernel=1 -> pure per-pixel channel mix, no
        // temporal context needed, safe to run on the whole volume at once).
        var x = CausalConv3D(z, "conv2", c, c, t, latH, latW, kt: 1, kh: 1, kw: 1);

        // 3. Decode each latent frame independently through the full decoder stack (parallelized across CPU threads).
        var frameResults = new float[t][];
        DiffusionParallel.For(0, t, fi =>
        {
            var frameLatent = new float[c * spatial];
            for (int ch = 0; ch < c; ch++)
                Array.Copy(x, (ch * t + fi) * spatial, frameLatent, ch * spatial, spatial);

            frameResults[fi] = DecodeSingleFrame(frameLatent, latH, latW);
        });

        return new List<float[]>(frameResults);
    }

    private float[] DecodeSingleFrame(float[] z, int latH, int latW)
    {
        const int t = 1;
        int curC = LatentChannels, curT = t, curH = latH, curW = latW;

        var x = CausalConv3D(z, "decoder.conv1", LatentChannels, Dims[0], curT, curH, curW);
        curC = Dims[0];

        x = ResidualBlock(x, "decoder.middle.0", curC, curC, curT, curH, curW);
        x = AttentionBlock(x, "decoder.middle.1", curC, curT, curH, curW);
        x = ResidualBlock(x, "decoder.middle.2", curC, curC, curT, curH, curW);

        int idx = 0;
        for (int i = 0; i < Dims.Length - 1; i++)
        {
            int inDim = Dims[i];
            int outDim = Dims[i + 1];
            if (i > 0) inDim /= 2;

            for (int j = 0; j < 3; j++) // num_res_blocks + 1 = 3
            {
                x = ResidualBlock(x, $"decoder.upsamples.{idx}", j == 0 ? inDim : outDim, outDim, curT, curH, curW);
                idx++;
            }
            curC = outDim;

            bool upFlag = i != Dims.Length - 2; // real: i != len(dim_mult) - 1
            if (upFlag)
            {
                // Spatial-only resample: the real temporal doubling is gated behind a previous
                // frame's cache (see class doc comment) and never fires for a first/only frame.
                (x, curC, curH, curW) = ResampleSpatial(x, $"decoder.upsamples.{idx}", curC, curT, curH, curW);
                idx++;
            }
        }

        x = RmsNorm3D(x, "decoder.head.0", curC, curT, curH, curW, eps: 1e-12f);
        DiffusionOps.SiluInPlace(x);
        x = CausalConv3D(x, "decoder.head.2", curC, 3, curT, curH, curW);

        var frame = new float[3 * curH * curW];
        int spatialOut = curH * curW;
        for (int ch = 0; ch < 3; ch++)
            for (int s = 0; s < spatialOut; s++)
                frame[ch * spatialOut + s] = Math.Clamp((x[ch * spatialOut + s] + 1.0f) * 0.5f, 0.0f, 1.0f);
        return frame;
    }

    // ── 3D Causal Convolution & Residual/Attention/Resample Blocks ─────────────────────────

    /// <summary>
    /// 3D Causal Convolution: pads (kt-1) frames on the left (causal, zero for the first/only
    /// frame -- see class doc comment), symmetric (kh/2, kw/2) spatial padding.
    /// </summary>
    private float[] CausalConv3D(float[] x, string weightPrefix, int inCh, int outCh, int t, int h, int w,
        int kt = 3, int kh = 3, int kw = 3)
    {
        var weight = GetWeight($"{weightPrefix}.weight", outCh * inCh * kt * kh * kw);
        var bias = GetWeight($"{weightPrefix}.bias", outCh);

        if (PackedSgemmF32.IsSupported)
            return CausalConv3DGemm(x, weight, bias, weightPrefix, inCh, outCh, t, h, w, kt, kh, kw);

        var output = new float[outCh * t * h * w];
        int padT = kt - 1;
        int padH = kh / 2;
        int padW = kw / 2;
        int spatial = h * w;

        // 1x1 Pointwise fast path (GEMM / inner product)
        if (kt == 1 && kh == 1 && kw == 1)
        {
            DiffusionParallel.For(0, outCh, oc =>
            {
                float b = bias[oc];
                int wBase = oc * inCh;

                for (int ti = 0; ti < t; ti++)
                {
                    int outOffset = (oc * t + ti) * spatial;
                    var outSpan = output.AsSpan(outOffset, spatial);
                    outSpan.Fill(b);

                    for (int ic = 0; ic < inCh; ic++)
                    {
                        float wVal = weight[wBase + ic];
                        if (wVal == 0f) continue;
                        int inOffset = (ic * t + ti) * spatial;
                        var inSpan = x.AsSpan(inOffset, spatial);

                        TensorPrimitives.MultiplyAdd(inSpan, wVal, outSpan, outSpan);
                    }
                }
            });
            return output;
        }

        DiffusionParallel.For(0, outCh, oc =>
        {
            float b = bias[oc];
            for (int outT = 0; outT < t; outT++)
            {
                int outOffset = (oc * t + outT) * spatial;
                var outSpan = output.AsSpan(outOffset, spatial);
                outSpan.Fill(b);

                for (int ic = 0; ic < inCh; ic++)
                for (int dt = 0; dt < kt; dt++)
                {
                    int inT = outT - padT + dt;
                    if (inT < 0 || inT >= t) continue;

                    int inFrameOff = (ic * t + inT) * spatial;
                    int weightSliceOff = (((oc * inCh + ic) * kt + dt) * kh) * kw;

                    for (int dh = 0; dh < kh; dh++)
                    for (int dw = 0; dw < kw; dw++)
                    {
                        float wVal = weight[weightSliceOff + dh * kw + dw];
                        if (wVal == 0f) continue;

                        int hShift = dh - padH;
                        int wShift = dw - padW;

                        int ohStart = Math.Max(0, -hShift);
                        int ohEnd = Math.Min(h, h - hShift);
                        int owStart = Math.Max(0, -wShift);
                        int owEnd = Math.Min(w, w - wShift);
                        int width = owEnd - owStart;
                        if (width <= 0) continue;

                        for (int oh = ohStart; oh < ohEnd; oh++)
                        {
                            int inH = oh + hShift;
                            int inRowOff = inFrameOff + inH * w + owStart + wShift;
                            int outRowOff = oh * w + owStart;

                            var inSlice = x.AsSpan(inRowOff, width);
                            var outSlice = outSpan.Slice(outRowOff, width);
                            TensorPrimitives.MultiplyAdd(inSlice, wVal, outSlice, outSlice);
                        }
                    }
                }
            }
        });

        return output;
    }

    // Packed conv weights for PackedSgemmF32, per (conv, temporal-tap variant). Native memory,
    // freed in Dispose.
    private readonly Dictionary<string, nint> _packedConv = new(StringComparer.Ordinal);

    /// <summary>
    /// Causal 3D conv as im2col + packed GEMM: <c>out[s, oc] = col[s, K] . W[oc, K]^T + b</c>, then
    /// transposed back to channel-major. Replaces a per-(oc, ic, tap) broadcast-multiply-add loop
    /// that never reused a weight across more than one row. For a single frame (t = 1) only the
    /// last temporal tap sees non-padding input (inT = outT - (kt-1) + dt), so K shrinks to
    /// inCh*kh*kw; otherwise the full inCh*kt*kh*kw with the causal zeros written into the columns.
    /// The spatial dimension is processed in chunks so the column buffer stays small.
    /// </summary>
    private unsafe float[] CausalConv3DGemm(float[] x, float[] weight, float[] bias, string prefix,
        int inCh, int outCh, int t, int h, int w, int kt, int kh, int kw)
    {
        int padT = kt - 1, padH = kh / 2, padW = kw / 2;
        int spatial = h * w;
        bool lastTapOnly = t == 1;
        // Single frame: only the last causal tap sees real input, so this is a plain 2D conv —
        // use the shared DiffusionOps.Conv2D (im2col + GEMM; measured equal to a dedicated path).
        if (lastTapOnly)
        {
            string k2 = prefix + "#k2d";
            if (!_weightCache.TryGetValue(k2, out var w2))
            {
                int khw2 = kh * kw;
                w2 = new float[outCh * inCh * khw2];
                for (int oc = 0; oc < outCh; oc++)
                    for (int ic = 0; ic < inCh; ic++)
                        Array.Copy(weight, ((oc * inCh + ic) * kt + (kt - 1)) * khw2, w2, (oc * inCh + ic) * khw2, khw2);
                _weightCache[k2] = w2;
            }
            return DiffusionOps.Conv2D(x, w2, bias, 1, inCh, h, w, outCh, kh, kw, 1, kh / 2);
        }
        int taps = lastTapOnly ? 1 : kt;
        int k = inCh * taps * kh * kw;

        string key = lastTapOnly ? prefix + "#t1" : prefix;
        if (!_packedConv.TryGetValue(key, out nint packedPtr))
        {
            float[] wMat;
            if (lastTapOnly && kt > 1)
            {
                wMat = new float[outCh * k];
                int khw = kh * kw;
                for (int oc = 0; oc < outCh; oc++)
                    for (int ic = 0; ic < inCh; ic++)
                        Array.Copy(weight, ((oc * inCh + ic) * kt + (kt - 1)) * khw, wMat, (oc * inCh + ic) * khw, khw);
            }
            else
            {
                wMat = weight; // already [oc][ic][dt][dh][dw] = [outCh, k] row-major
            }
            fixed (float* wp = wMat)
                packedPtr = (nint)PackedSgemmF32.PackWeights(wp, outCh, k);
            _packedConv[key] = packedPtr;
        }

        var output = new float[outCh * t * spatial];
        const int ChunkRows = 2048;
        var col = new float[(long)Math.Min(ChunkRows, spatial) * k];
        var outT_s = new float[(long)Math.Min(ChunkRows, spatial) * outCh];

        fixed (float* xp = x, colp = col, op = outT_s, bp = bias, outp = output)
        {
            float* xpl = xp, colpl = colp, opl = op, outpl = outp;
            for (int outT = 0; outT < t; outT++)
            {
                for (int s0 = 0; s0 < spatial; s0 += ChunkRows)
                {
                    int m = Math.Min(ChunkRows, spatial - s0);
                    // im2col: row = output position, column = (ic, dt, dh, dw)
                    DiffusionParallel.For(0, m, i =>
                    {
                        int s = s0 + i;
                        int oh = s / w, ow = s % w;
                        float* crow = colpl + (long)i * k;
                        int c = 0;
                        for (int ic = 0; ic < inCh; ic++)
                            for (int ti = 0; ti < taps; ti++)
                            {
                                int dt = lastTapOnly ? kt - 1 : ti;
                                int inT = outT - padT + dt;
                                bool tOk = inT >= 0 && inT < t;
                                float* frame = xpl + (long)(ic * t + (tOk ? inT : 0)) * spatial;
                                for (int dh = 0; dh < kh; dh++)
                                {
                                    int ih = oh + dh - padH;
                                    bool hOk = tOk && ih >= 0 && ih < h;
                                    for (int dw = 0; dw < kw; dw++)
                                    {
                                        int iw = ow + dw - padW;
                                        crow[c++] = hOk && iw >= 0 && iw < w ? frame[ih * w + iw] : 0f;
                                    }
                                }
                            }
                    });

                    PackedSgemmF32.Gemm(opl, colpl, (float*)packedPtr, bp, m, outCh, k);

                    // [m, outCh] -> output[oc, outT, s]
                    DiffusionParallel.For(0, outCh, oc =>
                    {
                        float* dst = outpl + (long)(oc * t + outT) * spatial + s0;
                        for (int i = 0; i < m; i++) dst[i] = opl[(long)i * outCh + oc];
                    });
                }
            }
        }
        return output;
    }

    /// <summary>Real `WanResidualBlock`: shortcut(x) + [norm1->silu->conv1(3x3x3)->norm2->silu->conv2(3x3x3)].</summary>
    private float[] ResidualBlock(float[] x, string prefix, int inCh, int outCh, int t, int h, int w)
    {
        var shortcut = inCh == outCh ? x : CausalConv3D(x, $"{prefix}.shortcut", inCh, outCh, t, h, w, kt: 1, kh: 1, kw: 1);

        var hState = RmsNorm3D(x, $"{prefix}.residual.0", inCh, t, h, w);
        DiffusionOps.SiluInPlace(hState);
        hState = CausalConv3D(hState, $"{prefix}.residual.2", inCh, outCh, t, h, w);

        hState = RmsNorm3D(hState, $"{prefix}.residual.3", outCh, t, h, w);
        DiffusionOps.SiluInPlace(hState);
        hState = CausalConv3D(hState, $"{prefix}.residual.6", outCh, outCh, t, h, w);

        TensorPrimitives.Add(hState, shortcut, hState);
        return hState;
    }

    /// <summary>Real `WanAttentionBlock`: single-head spatial self-attention per frame, combined
    /// `to_qkv` 1x1 conv (real 2D conv, not causal/3D -- confirmed against the real
    /// `decoder.middle.1.to_qkv.weight` [1152,384,1,1] shape) split into q/k/v.</summary>
    private float[] AttentionBlock(float[] x, string prefix, int ch, int t, int h, int w)
    {
        var identity = x;
        var normX = RmsNorm3D(x, $"{prefix}.norm", ch, t, h, w);

        var qkvW = GetWeight($"{prefix}.to_qkv.weight", 3 * ch * ch);
        var qkvB = GetWeight($"{prefix}.to_qkv.bias", 3 * ch);
        var projW = GetWeight($"{prefix}.proj.weight", ch * ch);
        var projB = GetWeight($"{prefix}.proj.bias", ch);

        int spatial = h * w;
        var output = new float[ch * t * spatial];
        float scale = 1f / MathF.Sqrt(ch);

        for (int ti = 0; ti < t; ti++)
        {
            // Pointwise (1x1) conv over channels at each spatial position -> qkv[3*ch, h*w].
            var qkv = new float[3 * ch * spatial];
            DiffusionParallel.For(0, 3 * ch, oc =>
            {
                float b = qkvB[oc];
                int wOff = oc * ch;
                int outOff = oc * spatial;
                var outSpan = qkv.AsSpan(outOff, spatial);
                outSpan.Fill(b);

                for (int ic = 0; ic < ch; ic++)
                {
                    float wVal = qkvW[wOff + ic];
                    if (wVal == 0f) continue;
                    int inOff = (ic * t + ti) * spatial;
                    var inSpan = normX.AsSpan(inOff, spatial);
                    TensorPrimitives.MultiplyAdd(inSpan, wVal, outSpan, outSpan);
                }
            });

            var attnOut = new float[ch * spatial];
            DiffusionParallel.For(0, spatial, si =>
            {
                var scores = new float[spatial];
                for (int sj = 0; sj < spatial; sj++)
                {
                    float dot = 0f;
                    for (int d = 0; d < ch; d++)
                        dot += qkv[d * spatial + si] * qkv[(ch + d) * spatial + sj];
                    scores[sj] = dot * scale;
                }
                float max = float.NegativeInfinity;
                for (int sj = 0; sj < spatial; sj++) if (scores[sj] > max) max = scores[sj];
                float sum = 0f;
                for (int sj = 0; sj < spatial; sj++) { scores[sj] = MathF.Exp(scores[sj] - max); sum += scores[sj]; }
                float invSum = 1f / sum;

                for (int d = 0; d < ch; d++)
                {
                    float acc = 0f;
                    for (int sj = 0; sj < spatial; sj++)
                        acc += scores[sj] * invSum * qkv[(2 * ch + d) * spatial + sj];
                    attnOut[d * spatial + si] = acc;
                }
            });

            DiffusionParallel.For(0, ch, oc =>
            {
                float b = projB[oc];
                int wOff = oc * ch;
                int outOff = (oc * t + ti) * spatial;
                var outSpan = output.AsSpan(outOff, spatial);
                outSpan.Fill(b);

                for (int ic = 0; ic < ch; ic++)
                {
                    float wVal = projW[wOff + ic];
                    if (wVal == 0f) continue;
                    int inOff = ic * spatial;
                    var inSpan = attnOut.AsSpan(inOff, spatial);
                    TensorPrimitives.MultiplyAdd(inSpan, wVal, outSpan, outSpan);
                }
            });
        }

        TensorPrimitives.Add(output, identity, output);
        return output;
    }

    /// <summary>Real `WanResample`'s spatial half (always runs): nearest 2x spatial upsample +
    /// Conv2d(dim -> dim/2, kernel 3, pad 1), applied per-frame. The temporal doubling half is
    /// gated behind a previous frame's causal-conv cache and never fires for a first/only frame
    /// -- see class doc comment.</summary>
    private (float[] output, int outC, int outH, int outW) ResampleSpatial(float[] x, string prefix, int c, int t, int h, int w)
    {
        int outC = c / 2;
        int outH = h * 2, outW = w * 2;
        if (PackedSgemmF32.IsSupported)
        {
            // Nearest x2 upsample, then the 3x3 conv (zero pad 1) through the im2col GEMM path —
            // identical to the fused loop below, which reads input (oh + dh - 1) / 2 per tap.
            var up = new float[(long)c * t * outH * outW];
            int inSpatial = h * w;
            DiffusionParallel.For(0, c * t, ct =>
            {
                int src = ct * inSpatial, dst = ct * outH * outW;
                for (int oh = 0; oh < outH; oh++)
                {
                    int inRow = src + (oh >> 1) * w, outRow = dst + oh * outW;
                    for (int ow = 0; ow < outW; ow++) up[outRow + ow] = x[inRow + (ow >> 1)];
                }
            });
            var convOut = CausalConv3D(up, $"{prefix}.resample.1", c, outC, t, outH, outW, kt: 1, kh: 3, kw: 3);
            return (convOut, outC, outH, outW);
        }

        var weight = GetWeight($"{prefix}.resample.1.weight", outC * c * 3 * 3);
        var bias = GetWeight($"{prefix}.resample.1.bias", outC);

        var output = new float[outC * t * outH * outW];
        int spatialOut = outH * outW;

        DiffusionParallel.For(0, outC, oc =>
        {
            float b = bias[oc];
            for (int ti = 0; ti < t; ti++)
            {
                int outOff = (oc * t + ti) * spatialOut;
                var outSpan = output.AsSpan(outOff, spatialOut);
                outSpan.Fill(b);

                for (int ic = 0; ic < c; ic++)
                {
                    int inFrameOff = (ic * t + ti) * (h * w);
                    int weightOff = (oc * c + ic) * 9;

                    for (int dh = 0; dh < 3; dh++)
                    for (int dw = 0; dw < 3; dw++)
                    {
                        float wVal = weight[weightOff + dh * 3 + dw];
                        if (wVal == 0f) continue;

                        int hShift = dh - 1;
                        int wShift = dw - 1;

                        int ohStart = Math.Max(0, -hShift);
                        int ohEnd = Math.Min(outH, outH - hShift);
                        int owStart = Math.Max(0, -wShift);
                        int owEnd = Math.Min(outW, outW - wShift);

                        for (int oh = ohStart; oh < ohEnd; oh++)
                        {
                            int inH = (oh + hShift) / 2;
                            int inRowOff = inFrameOff + inH * w;
                            int outRowOff = oh * outW;

                            for (int ow = owStart; ow < owEnd; ow++)
                            {
                                int inW = (ow + wShift) / 2;
                                outSpan[outRowOff + ow] += x[inRowOff + inW] * wVal;
                            }
                        }
                    }
                }
            }
        });

        return (output, outC, outH, outW);
    }

    /// <summary>Real `WanRMS_norm`: `L2normalize(x, dim=channel) * sqrt(channels) * gamma`
    /// (mathematically the standard `x / rms(x) * gamma`, no bias -- confirmed no bias tensor in
    /// the real checkpoint), real key is `.gamma`, not `.weight`. eps=1e-12 (real default).</summary>
    private float[] RmsNorm3D(float[] x, string prefix, int c, int t, int h, int w, float eps = 1e-12f)
    {
        var gamma = GetWeight($"{prefix}.gamma", c);
        var output = new float[x.Length];
        int spatial = h * w;

        for (int ti = 0; ti < t; ti++)
        {
            DiffusionParallel.For(0, spatial, s =>
            {
                float sumSq = 0f;
                for (int ch = 0; ch < c; ch++)
                {
                    float v = x[(ch * t + ti) * spatial + s];
                    sumSq += v * v;
                }
                float invRms = 1f / MathF.Sqrt(sumSq / c + eps);
                for (int ch = 0; ch < c; ch++)
                {
                    int idx = (ch * t + ti) * spatial + s;
                    output[idx] = x[idx] * invRms * gamma[ch];
                }
            });
        }

        return output;
    }

    private float[] GetWeight(string name, int expectedLength)
    {
        if (_weightCache.TryGetValue(name, out var cached)) return cached;

        if (_weights is null || !_weights.Contains(name))
            throw new InvalidOperationException($"Wan VAE tensor not found: '{name}' (expected {expectedLength} elements).");

        var data = _weights.ReadF32(name);
        if (data.Length != expectedLength)
            throw new InvalidOperationException($"Wan VAE tensor '{name}' has {data.Length} elements, expected {expectedLength}.");

        _weightCache[name] = data;
        return data;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weightCache.Clear();
            foreach (var p in _packedConv.Values)
                unsafe { System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p); }
            _packedConv.Clear();
        }
    }
}
