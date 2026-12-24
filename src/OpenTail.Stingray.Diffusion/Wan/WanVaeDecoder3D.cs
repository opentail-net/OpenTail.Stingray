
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

    /// <param name="backend">A graphics device decodes single pictures; several frames are decoded on the processor.</param>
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

        var stages = Stages();
        if (t == 1 && WanConverterOnDevice.RunsOn(_backend, stages, latH, latW))
        {
            var picture = WanConverterOnDevice.Decode(_backend!, ReadForOneFrame, z, c, Dims[0], stages, 3, latH, latW);
            ToUnitRange(picture);
            return [picture];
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

    private static void ToUnitRange(float[] x)
    {
        TensorPrimitives.Add(x, 1f, x);
        TensorPrimitives.Multiply(x, 0.5f, x);
        TensorPrimitives.Clamp(x, 0f, 1f, x);
    }

    /// <summary>The same stages as <see cref="DecodeSingleFrame"/> walks through, for the graphics device.</summary>
    private static WanConverterOnDevice.Stage[] Stages()
    {
        var stages = new WanConverterOnDevice.Stage[Dims.Length - 1];
        int index = 0;
        for (int i = 0; i < stages.Length; i++)
        {
            int outCh = Dims[i + 1];
            string[] blocks = [$"decoder.upsamples.{index}", $"decoder.upsamples.{index + 1}", $"decoder.upsamples.{index + 2}"];
            bool last = i == stages.Length - 1;
            stages[i] = new(blocks, i > 0 ? Dims[i] / 2 : Dims[i], outCh, last ? null : $"decoder.upsamples.{index + 3}.resample.1", outCh / 2, ShortcutFrames: 0);
            index += 4;
        }
        return stages;
    }

    /// <summary>A tensor as one frame uses it: of a 3x3x3 convolution only the last of the three times, as nothing came before the frame. Not kept in memory.</summary>
    private float[] ReadForOneFrame(string name, int length)
    {
        if (_weights is null || !_weights.Contains(name))
            throw new InvalidOperationException($"Wan VAE tensor not found: '{name}' (expected {length} elements).");
        var data = _weights.ReadF32(name);
        if (data.Length == length) return data;
        if (data.Length != 3 * length || length % 9 != 0)
            throw new InvalidOperationException($"Wan VAE tensor '{name}' has {data.Length} elements, expected {length} or {3 * length}.");
        var last = new float[length];
        for (int pair = 0; pair < length / 9; pair++) data.AsSpan((pair * 3 + 2) * 9, 9).CopyTo(last.AsSpan(pair * 9));
        return last;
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
    /// Causal 3D convolution as a sum of 2D convolutions: output frame t adds up, over the temporal taps that fall inside the clip
    /// (the padding before the first frame is zero), the tap's 2D convolution of its source frame, so it runs on the blocked
    /// <see cref="DiffusionOps.Conv2D"/>. Until 2026-12-22 it built one patch matrix of inCh*27 columns per 2048 pixels.
    /// </summary>
    private float[] CausalConv3D(float[] x, string weightPrefix, int inCh, int outCh, int t, int h, int w,
        int kt = 3, int kh = 3, int kw = 3)
    {
        var weight = GetWeight($"{weightPrefix}.weight", outCh * inCh * kt * kh * kw);
        var bias = GetWeight($"{weightPrefix}.bias", outCh);

        int spatial = h * w;
        var output = new float[outCh * t * spatial];
        var frame = t == 1 ? x : new float[inCh * spatial];
        for (int outT = 0; outT < t; outT++)
        {
            bool first = true;
            for (int dt = Math.Max(0, kt - 1 - outT); dt < kt; dt++)
            {
                int inT = outT - (kt - 1) + dt;
                if (t > 1)
                    for (int ic = 0; ic < inCh; ic++)
                        Array.Copy(x, (ic * t + inT) * spatial, frame, ic * spatial, spatial);

                var y = DiffusionOps.Conv2D(frame, TemporalTap(weightPrefix, weight, outCh * inCh, kt, kh * kw, dt),
                    first ? bias : null, 1, inCh, h, w, outCh, kh, kw, 1, kh / 2);
                for (int oc = 0; oc < outCh; oc++)
                {
                    var dst = output.AsSpan((oc * t + outT) * spatial, spatial);
                    var part = y.AsSpan(oc * spatial, spatial);
                    if (first) part.CopyTo(dst); else TensorPrimitives.Add(dst, part, dst);
                }
                first = false;
            }
        }
        return output;
    }

    /// <summary>The 2D weight [outCh, inCh, kh, kw] of temporal tap <paramref name="dt"/> of a 3D weight, kept for the next call.</summary>
    private float[] TemporalTap(string prefix, float[] weight, int pairs, int kt, int khw, int dt)
    {
        if (kt == 1) return weight;
        string key = $"{prefix}#tap{dt}";
        lock (_weightCache)
        {
            if (!_weightCache.TryGetValue(key, out var tap))
            {
                tap = new float[pairs * khw];
                for (int i = 0; i < pairs; i++)
                    Array.Copy(weight, (i * kt + dt) * khw, tap, i * khw, khw);
                _weightCache[key] = tap;
            }
            return tap;
        }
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
        int spatial = h * w;
        var qkv = CausalConv3D(RmsNorm3D(x, $"{prefix}.norm", ch, t, h, w), $"{prefix}.to_qkv", ch, 3 * ch, t, h, w, kt: 1, kh: 1, kw: 1);
        float[] attended;
        if (t == 1)
            attended = AttendPositions(qkv, ch, spatial);
        else
        {
            attended = new float[ch * t * spatial];
            var frame = new float[3 * ch * spatial];
            for (int ti = 0; ti < t; ti++)
            {
                for (int c = 0; c < 3 * ch; c++) Array.Copy(qkv, (c * t + ti) * spatial, frame, c * spatial, spatial);
                var part = AttendPositions(frame, ch, spatial);
                for (int c = 0; c < ch; c++) Array.Copy(part, c * spatial, attended, (c * t + ti) * spatial, spatial);
            }
        }
        var output = CausalConv3D(attended, $"{prefix}.proj", ch, ch, t, h, w, kt: 1, kh: 1, kw: 1);
        TensorPrimitives.Add(output, x, output);
        return output;
    }

    /// <summary>One-head attention over the positions of one frame: queries, keys and values as planes [3 * ch, positions] in, planes [ch, positions] out.
    /// The Qwen-Image 2.1 decoder uses it too.</summary>
    internal static float[] AttendPositions(float[] qkv, int ch, int positions)
    {
        var rows = new float[3][];
        for (int part = 0; part < 3; part++)
        {
            var to = rows[part] = new float[positions * ch];
            for (int c = 0; c < ch; c++)
            {
                var plane = qkv.AsSpan((part * ch + c) * positions, positions);
                for (int s = 0; s < plane.Length; s++) to[s * ch + c] = plane[s];
            }
        }
        var attended = new float[positions * ch];
        PackedAttention.Run(rows[0], rows[1], rows[2], attended, positions, positions, 1, ch, parallel: DiffusionParallel.Options());
        var planes = new float[ch * positions];
        for (int c = 0; c < ch; c++)
        {
            var plane = planes.AsSpan(c * positions, positions);
            for (int s = 0; s < plane.Length; s++) plane[s] = attended[s * ch + c];
        }
        return planes;
    }

    /// <summary>Real `WanResample`'s spatial half (always runs): nearest 2x spatial upsample +
    /// Conv2d(dim -> dim/2, kernel 3, pad 1), applied per-frame. The temporal doubling half is
    /// gated behind a previous frame's causal-conv cache and never fires for a first/only frame
    /// -- see class doc comment.</summary>
    private (float[] output, int outC, int outH, int outW) ResampleSpatial(float[] x, string prefix, int c, int t, int h, int w)
    {
        int outC = c / 2;
        int outH = h * 2, outW = w * 2;
        // Nearest x2 upsample, then the 3x3 convolution (zero padding 1).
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

    /// <summary>Real `WanRMS_norm`: `L2normalize(x, dim=channel) * sqrt(channels) * gamma`
    /// (mathematically the standard `x / rms(x) * gamma`, no bias -- confirmed no bias tensor in
    /// the real checkpoint), real key is `.gamma`, not `.weight`. eps=1e-12 (real default).</summary>
    private float[] RmsNorm3D(float[] x, string prefix, int c, int t, int h, int w, float eps = 1e-12f) =>
        ChannelRmsNorm(x, GetWeight($"{prefix}.gamma", c), c, t, h, w, eps);

    /// <summary>The same norm with a given gamma, over [c, t, h, w]; the Qwen-Image 2.1 decoder uses it too.</summary>
    internal static float[] ChannelRmsNorm(float[] x, float[] gamma, int c, int t, int h, int w, float eps)
    {
        const int Block = 4096;
        var output = new float[x.Length];
        int spatial = h * w, blocks = (spatial + Block - 1) / Block;

        // A block of neighbouring positions at a time, channel by channel: walking the channels of one position jumps over a whole plane at every step.
        DiffusionParallel.For(0, t * blocks, job =>
        {
            int ti = job / blocks, start = job % blocks * Block, count = Math.Min(Block, spatial - start);
            Span<float> scale = stackalloc float[Block];
            scale = scale[..count];
            scale.Clear();
            for (int ch = 0; ch < c; ch++)
            {
                var from = x.AsSpan((ch * t + ti) * spatial + start, count);
                TensorPrimitives.MultiplyAdd(from, from, scale, scale);
            }
            for (int s = 0; s < scale.Length; s++) scale[s] = 1f / MathF.Sqrt(scale[s] / c + eps);
            for (int ch = 0; ch < c; ch++)
            {
                int offset = (ch * t + ti) * spatial + start;
                var to = output.AsSpan(offset, count);
                TensorPrimitives.Multiply(x.AsSpan(offset, count), scale, to);
                TensorPrimitives.Multiply(to, gamma[ch], to);
            }
        });

        return output;
    }

    /// <summary>The frames are decoded in parallel: one lock covers the cache and the loader behind it.</summary>
    private float[] GetWeight(string name, int expectedLength)
    {
        lock (_weightCache)
            return ReadWeight(name, expectedLength);
    }

    private float[] ReadWeight(string name, int expectedLength)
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
        }
    }
}
