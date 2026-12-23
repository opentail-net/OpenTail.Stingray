using System.Numerics.Tensors;

namespace OpenTail.Stingray.Audio.Rvc;

/// <summary>
/// Real RVC synthesizer forward pass, transcribed directly from
/// `examples/audio.cpp/src/models/rvc/synthesizer.cpp`'s `build_text_encoder_stats`/
/// `build_flow_reverse`/`build_generator` (not guessed) -- see
/// `docs/audio-review-progress.md`'s RVC section for the architecture notes. A VITS-style
/// pipeline: a 6-layer relative-position-attention text encoder produces per-frame Gaussian
/// (mean, log-std) statistics over a 192-dim latent; a sampled `z_p` is pushed backward through a
/// 4-block affine-coupling normalizing flow (conditioned on a speaker embedding) to get `z`; `z`
/// then drives an NSF-HiFiGAN generator (with a sine-excitation source for f0-aware models) to
/// produce the final waveform. Tensors are channel-major flat arrays (`[C*T]`, index `c*T+t`,
/// matching this codebase's `HiFTVocoderKernels` convention) except where noted.
/// </summary>
public static class RvcSynthesizerEncoder
{
    private const float LReluSlope = 0.1f;

    /// <summary>All real intermediate tensors, exposed for golden-verification against the
    /// reference's own `rvc.synth.{m,logs,z_p,z,raw_output}` traces. All channel-major [C*T]
    /// except <see cref="Audio"/> (raw waveform samples).</summary>
    public readonly record struct ForwardResult(float[] M, float[] Logs, float[] Zp, float[] Z, float[] Audio);

    /// <summary>Real end-to-end forward pass. <paramref name="featuresBtc"/> is frame-major
    /// [frames][featureDim] (HuBERT content, optionally retrieval-blended). <paramref
    /// name="pitchIds"/>/<paramref name="sineSource"/> are only used when <c>weights.HasF0</c>.
    /// <paramref name="noiseChannelMajor"/> is the real Gaussian noise added to `z_p`
    /// (`[InterChannels*frames]`, channel-major) -- the reference generates this via a
    /// Philox-based CUDA RNG (`generate_torch_cuda_randn`, seed 1234) that this port does not
    /// replicate; for golden verification, pass the reference's own dumped noise array directly
    /// rather than trying to reproduce its RNG bit-for-bit. Returns the raw generator waveform
    /// (pre RMS-mix / pad-crop, matching the reference's own `RvcSynthesizerOutput.audio` before
    /// `native_pipeline.cpp`'s post-processing).</summary>
    public static ForwardResult Forward(
        RvcSynthesizerWeights w,
        float[][] featuresBtc,
        int[] pitchIds,
        ReadOnlySpan<float> sineSource,
        int speakerId,
        ReadOnlySpan<float> noiseChannelMajor)
    {
        int frames = featuresBtc.Length;
        var (m, logs) = BuildTextEncoderStats(w, featuresBtc, pitchIds);
        Prof("text encoder");

        int inter = RvcSynthesizerWeights.InterChannels;
        var zp = new float[inter * frames];
        for (int i = 0; i < zp.Length; i++)
            zp[i] = m[i] + MathF.Exp(logs[i]) * noiseChannelMajor[i] * 0.66666f;

        var g = SpeakerEmbedding(w, speakerId); // [GinChannels]
        var z = BuildFlowReverse(w, zp, frames, g);
        Prof("flow");
        var audio = BuildGenerator(w, z, frames, g, sineSource);
        return new ForwardResult(m, logs, zp, z, audio);
    }

    /// <summary>Convenience overload for non-golden-verification callers: samples its own noise
    /// from <paramref name="noiseRng"/> instead of requiring an externally-supplied array.</summary>
    public static ForwardResult Forward(
        RvcSynthesizerWeights w,
        float[][] featuresBtc,
        int[] pitchIds,
        ReadOnlySpan<float> sineSource,
        int speakerId,
        Random noiseRng)
    {
        int frames = featuresBtc.Length;
        var noise = new float[RvcSynthesizerWeights.InterChannels * frames];
        for (int i = 0; i < noise.Length; i++) noise[i] = SampleStandardNormal(noiseRng);
        return Forward(w, featuresBtc, pitchIds, sineSource, speakerId, noise);
    }

    private static readonly bool s_prof = Environment.GetEnvironmentVariable("STINGRAY_RVC_PROFILE") == "1";
    private static readonly System.Diagnostics.Stopwatch s_profSw = System.Diagnostics.Stopwatch.StartNew();
    private static void Prof(string stage) { if (!s_prof) return; Console.WriteLine($"[RvcSynth]   {stage}: {s_profSw.Elapsed.TotalSeconds:F2}s"); s_profSw.Restart(); }

    private static float SampleStandardNormal(Random rng)
    {
        double u1 = 1.0 - rng.NextDouble();
        double u2 = rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    // ---------------------------------------------------------------- text encoder

    private static (float[] M, float[] Logs) BuildTextEncoderStats(RvcSynthesizerWeights w, float[][] featuresBtc, int[] pitchIds)
    {
        int frames = featuresBtc.Length;
        int hidden = RvcSynthesizerWeights.HiddenChannels;
        int featureDim = featuresBtc[0].Length;

        // x[t] = emb_phone(features[t]) [+ emb_pitch[pitchIds[t]]], scaled, leaky-relu'd.
        var xBtc = DenseKernels.LinearBatchedRows(featuresBtc, w.EmbPhoneWeight, w.EmbPhoneBias, featureDim, hidden);
        float scale = MathF.Sqrt(hidden);
        for (int t = 0; t < frames; t++)
        {
            var row = xBtc[t].AsSpan();
            if (w.HasF0) TensorPrimitives.Add(row, w.EmbPitchWeight.AsSpan(pitchIds[t] * hidden, hidden), row);
            TensorPrimitives.Multiply(row, scale, row);
            HifiGanKernels.LeakyReluInPlace(row, LReluSlope);
        }

        var x = ToChannelMajor(xBtc, hidden, frames);
        for (int layer = 0; layer < RvcSynthesizerWeights.TextLayers; layer++)
        {
            var attn = w.AttnLayers[layer];
            var y = VitsAttentionKernels.RelPositionSelfAttention(x, frames, hidden, RvcSynthesizerWeights.Heads, RvcSynthesizerWeights.RelativeWindowSize,
                attn.ConvQ.Weight, attn.ConvQ.Bias, attn.ConvK.Weight, attn.ConvK.Bias, attn.ConvV.Weight, attn.ConvV.Bias, attn.ConvO.Weight, attn.ConvO.Bias,
                attn.EmbRelK, attn.EmbRelV);
            AddInPlace(x, y);
            x = VitsAttentionKernels.LayerNormChannelFirst(x, hidden, frames, w.NormLayers1[layer].Gamma, w.NormLayers1[layer].Beta);
            y = Ffn(x, hidden, frames, w.FfnConv1[layer], w.FfnConv2[layer]);
            AddInPlace(x, y);
            x = VitsAttentionKernels.LayerNormChannelFirst(x, hidden, frames, w.NormLayers2[layer].Gamma, w.NormLayers2[layer].Beta);
        }

        // enc_p.proj: Conv1d(hidden -> InterChannels*2, kernel=1), applied as a per-frame Linear.
        int interX2 = RvcSynthesizerWeights.InterChannels * 2;
        var stats = Conv1dK1Bct(x, hidden, frames, w.ProjWeight, w.ProjBias, interX2);

        int inter = RvcSynthesizerWeights.InterChannels;
        var m = new float[inter * frames];
        var logs = new float[inter * frames];
        Array.Copy(stats, 0, m, 0, inter * frames);
        Array.Copy(stats, inter * frames, logs, 0, inter * frames);
        return (m, logs);
    }

    private static float[] Ffn(float[] xBct, int hidden, int frames, RvcConv1d conv1, RvcConv1d conv2)
    {
        int filter = RvcSynthesizerWeights.FilterChannels;
        var y = Conv1dSamePad(xBct, hidden, frames, conv1.Weight, conv1.Bias, filter, kernel: 3);
        TensorPrimitives.Max(y, 0f, y); // real ReluModule (not leaky) in rvc_ffn
        return Conv1dSamePad(y, filter, frames, conv2.Weight, conv2.Bias, hidden, kernel: 3);
    }

    // ---------------------------------------------------------------- flow

    private static float[] BuildFlowReverse(RvcSynthesizerWeights w, float[] zpBct, int frames, float[] g)
    {
        int inter = RvcSynthesizerWeights.InterChannels;
        var z = zpBct;
        z = FlipChannels(z, inter, frames);
        z = ResidualCouplingReverse(z, inter, frames, g, w.Flows[3]);
        z = FlipChannels(z, inter, frames);
        z = ResidualCouplingReverse(z, inter, frames, g, w.Flows[2]);
        z = FlipChannels(z, inter, frames);
        z = ResidualCouplingReverse(z, inter, frames, g, w.Flows[1]);
        z = FlipChannels(z, inter, frames);
        z = ResidualCouplingReverse(z, inter, frames, g, w.Flows[0]);
        return z;
    }

    private static float[] FlipChannels(float[] x, int channels, int frames)
    {
        var output = new float[x.Length];
        for (int c = 0; c < channels; c++)
            Array.Copy(x, (channels - 1 - c) * frames, output, c * frames, frames);
        return output;
    }

    private static float[] ResidualCouplingReverse(float[] x, int channels, int frames, float[] g, RvcFlow flow)
    {
        int half = channels / 2;
        var x0 = new float[half * frames];
        var x1 = new float[half * frames];
        Array.Copy(x, 0, x0, 0, half * frames);
        Array.Copy(x, half * frames, x1, 0, half * frames);

        var h = Conv1dK1Bct(x0, half, frames, flow.Pre.Weight, flow.Pre.Bias, RvcSynthesizerWeights.HiddenChannels);
        // The speaker is the same at every frame, so its projection is worked out once.
        int hidden = RvcSynthesizerWeights.HiddenChannels;
        var condition = LinearRow(g, flow.CondLayer.Weight, flow.CondLayer.Bias, RvcSynthesizerWeights.GinChannels, hidden * 2 * flow.InLayers.Length);
        h = VitsAttentionKernels.WaveNet(h, hidden, frames, [.. flow.InLayers.Select(l => l.Weight)], [.. flow.InLayers.Select(l => l.Bias)],
            [.. flow.ResSkipLayers.Select(l => l.Weight)], [.. flow.ResSkipLayers.Select(l => l.Bias)], kernel: 5, condition);
        var mean = Conv1dK1Bct(h, RvcSynthesizerWeights.HiddenChannels, frames, flow.Post.Weight, flow.Post.Bias, half);
        TensorPrimitives.Subtract(x1, mean, x1);

        var output = new float[channels * frames];
        Array.Copy(x0, 0, output, 0, half * frames);
        Array.Copy(x1, 0, output, half * frames, half * frames);
        return output;
    }

    // ---------------------------------------------------------------- generator

    private static float[] BuildGenerator(RvcSynthesizerWeights w, float[] z, int frames, float[] g, ReadOnlySpan<float> sineSource)
    {
        int inter = RvcSynthesizerWeights.InterChannels;
        float[]? sourceBct = null;
        if (w.HasF0)
        {
            // dec.m_source.l_linear: Linear(1,1) applied per sample, then tanh, then transposed to BCT (1 channel).
            var source = new float[sineSource.Length];
            for (int i = 0; i < sineSource.Length; i++)
                source[i] = MathF.Tanh(sineSource[i] * w.SourceLinearWeight![0] + w.SourceLinearBias![0]);
            sourceBct = source;
        }

        var x = Conv1dSamePad(z, inter, frames, w.DecConvPre.Weight, w.DecConvPre.Bias, 512, kernel: 7);
        var cond = LinearRow(g, w.DecCond.Weight, w.DecCond.Bias, RvcSynthesizerWeights.GinChannels, 512);
        for (int c = 0; c < 512; c++)
        {
            var row = x.AsSpan(c * frames, frames);
            TensorPrimitives.Add(row, cond[c], row);
        }

        int[] channels = [256, 128, 64, 32];
        int[] inChannels = [512, 256, 128, 64];
        int[] kernels = [3, 7, 11];
        int t = frames;
        int curCh = 512;

        for (int up = 0; up < 4; up++)
        {
            int upRate = w.UpsampleRates[up];
            int upKernel = w.UpsampleKernelSizes[up];
            HifiGanKernels.LeakyReluInPlace(x, LReluSlope);

            int padding = (upKernel - upRate) / 2;
            var (upsampled, newT) = ConvTranspose1dPyTorch(x, curCh, t, w.DecUps[up].Weight, w.DecUps[up].Bias, channels[up], upKernel, upRate, padding);
            Prof($"gen up{up} convT");
            x = upsampled;
            t = newT;
            curCh = channels[up];

            if (w.HasF0)
            {
                int noiseStride = 1;
                for (int next = up + 1; next < 4; next++) noiseStride *= w.UpsampleRates[next];
                int noiseKernel = noiseStride == 1 ? 1 : noiseStride * 2;
                int noisePadding = noiseStride / 2;
                var xSource = Conv1dStrided(sourceBct!, 1, sourceBct!.Length, w.DecNoiseConvs[up]!.Value.Weight, w.DecNoiseConvs[up]!.Value.Bias, curCh, noiseKernel, noiseStride, noisePadding);
                int n = Math.Min(xSource.Length, x.Length);
                TensorPrimitives.Add(x.AsSpan(0, n), xSource.AsSpan(0, n), x);
            }

            Prof($"gen up{up} noise conv");
            float[]? sum = null;
            for (int kernelIndex = 0; kernelIndex < 3; kernelIndex++)
            {
                var rb = ResBlock1(x, curCh, t, w.DecResBlocks[up * 3 + kernelIndex], kernels[kernelIndex]);
                if (sum is null) sum = rb;
                else TensorPrimitives.Add(sum, rb, sum);
            }
            TensorPrimitives.Divide(sum!, 3f, x);
            Prof($"gen up{up} resblocks (t={t}, ch={curCh})");
        }

        HifiGanKernels.LeakyReluInPlace(x, LReluSlope);
        var post = Conv1dSamePad(x, curCh, t, w.DecConvPostWeight, bias: null, outCh: 1, kernel: 7);
        TensorPrimitives.Tanh(post, post);
        return post;
    }

    private static float[] ResBlock1(float[] x, int channels, int t, RvcResBlock1 block, int kernel)
    {
        int[] dilations = [1, 3, 5];
        var current = x;
        for (int layer = 0; layer < 3; layer++)
        {
            var xt = (float[])current.Clone();
            HifiGanKernels.LeakyReluInPlace(xt, LReluSlope);
            int dilation = dilations[layer];
            int padding = (kernel * dilation - dilation) / 2;
            xt = Conv1dDilatedSamePad(xt, channels, t, block.Convs1[layer].Weight, block.Convs1[layer].Bias, channels, kernel, dilation, padding);
            HifiGanKernels.LeakyReluInPlace(xt, LReluSlope);
            xt = Conv1dSamePad(xt, channels, t, block.Convs2[layer].Weight, block.Convs2[layer].Bias, channels, kernel);
            TensorPrimitives.Add(xt, current, xt);
            current = xt;
        }
        return current;
    }

    // ---------------------------------------------------------------- shared primitives

    private static float[] SpeakerEmbedding(RvcSynthesizerWeights w, int speakerId)
    {
        int gin = RvcSynthesizerWeights.GinChannels;
        var g = new float[gin];
        Array.Copy(w.EmbGWeight, speakerId * gin, g, 0, gin);
        return g;
    }

    private static float[] ToChannelMajor(float[][] btc, int channels, int frames)
    {
        var output = new float[channels * frames];
        for (int t = 0; t < frames; t++)
            for (int c = 0; c < channels; c++)
                output[c * frames + t] = btc[t][c];
        return output;
    }

    private static void AddInPlace(float[] a, float[] b) => TensorPrimitives.Add(a, b, a);

    // Perf-sweep horizontal pass (docs/4-performance/perf-sweep-plan.md): was a naive O(outDim*inDim) scalar
    // loop, same anti-pattern found and fixed in Voxtral -- delegates to the shared SIMD/parallel
    // helper (OpenTail.Stingray.Audio.Primitives.DenseKernels).
    private static float[] LinearRow(float[] input, float[] weight, float[] bias, int inDim, int outDim) =>
        OpenTail.Stingray.Audio.Primitives.DenseKernels.Linear(input, weight, bias, inDim, outDim);


    // ── Conv helpers ────────────────────────────────────────────────────────
    // All tensors are channel-major [C][T]; weights are PyTorch [outCh, inCh, kernel]. The stride-1
    // convs are computed as row-wise axpys (out[oc, t] += w[oc,ic,k] * x[ic, t - pad + k*dil] over
    // the whole valid t range at once, vectorized) in parallel over output channels; the old
    // per-output-sample scalar loops (inner loop striding by `frames` through memory) made the
    // synthesizer ~96% of RVC's runtime (2026-09-25 perf pass).

    /// <summary>Conv1d(kernel=1) over a [C][T] channel-major tensor -- a per-frame Linear over channels.</summary>
    private static float[] Conv1dK1Bct(float[] x, int inCh, int frames, float[] weight, float[] bias, int outCh)
        => Conv1dStride1(x, inCh, frames, weight, bias, outCh, kernel: 1, dilation: 1, padding: 0);

    /// <summary>Real "same"-padding (stride 1, dilation 1) Conv1d.</summary>
    private static float[] Conv1dSamePad(float[] x, int inCh, int frames, float[] weight, float[]? bias, int outCh, int kernel)
        => Conv1dStride1(x, inCh, frames, weight, bias, outCh, kernel, dilation: 1, padding: (kernel - 1) / 2);

    private static float[] Conv1dDilatedSamePad(float[] x, int inCh, int frames, float[] weight, float[] bias, int outCh, int kernel, int dilation, int padding)
        => Conv1dStride1(x, inCh, frames, weight, bias, outCh, kernel, dilation, padding);

    private static float[] Conv1dStride1(float[] x, int inCh, int frames, float[] weight, float[]? bias, int outCh, int kernel, int dilation, int padding)
        => HifiGanKernels.Conv1dPadded(x, inCh, frames, weight, bias, outCh, kernel, dilation, padding);

    private static float[] Conv1dStrided(float[] x, int inCh, int inLen, float[] weight, float[] bias, int outCh, int kernel, int stride, int padding)
    {
        int outLen = (inLen + 2 * padding - kernel) / stride + 1;
        var output = new float[outCh * outLen];
        Parallel.For(0, outCh, oc =>
        {
            var o = output.AsSpan(oc * outLen, outLen);
            o.Fill(bias[oc]);
            int wBase = oc * inCh * kernel;
            for (int ic = 0; ic < inCh; ic++)
            {
                int xBase = ic * inLen, wIcBase = wBase + ic * kernel;
                for (int ot = 0; ot < outLen; ot++)
                {
                    int start = ot * stride - padding;
                    int k0 = Math.Max(0, -start), k1 = Math.Min(kernel, inLen - start);
                    float sum = 0f;
                    for (int k = k0; k < k1; k++) sum += weight[wIcBase + k] * x[xBase + start + k];
                    o[ot] += sum;
                }
            }
        });
        return output;
    }

    private static (float[] Output, int OutLen) ConvTranspose1dPyTorch(float[] x, int inCh, int inLen, float[] weight, float[] bias, int outCh, int kernel, int stride, int padding) =>
        (HifiGanKernels.ConvTranspose1dCropped(x, inCh, inLen, weight, bias, outCh, kernel, stride, padding), (inLen - 1) * stride + kernel - 2 * padding);
}
