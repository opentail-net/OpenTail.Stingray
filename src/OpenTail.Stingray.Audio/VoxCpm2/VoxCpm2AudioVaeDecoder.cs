using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.VoxCpm2;

/// <summary>
/// Native C# port of VoxCPM2 AudioVAE's real decoder forward pass, from
/// `examples/audio.cpp/src/models/voxcpm2/audiovae.cpp`'s `build_decoder`/`decoder_block`/
/// `residual_unit`/`causal_conv1d`/`causal_conv_transpose1d`/`snake_exact`/`apply_sr_condition`
/// (not guessed). Real, DAC-lineage architecture (same family as this codebase's existing
/// <see cref="Parler.DacDecoder"/>) but NOT identical: every conv here is CAUSAL (left-pad only,
/// no lookahead -- this codec is designed for streaming), the first decoder stage is a real
/// depthwise+pointwise separable conv pair (not a single full conv), residual units' first conv
/// is DEPTHWISE (not full, unlike DAC's), and each decoder block applies a real per-checkpoint
/// FiLM-style sample-rate conditioning (`sr_cond`: `x*scale+bias`, a fixed vector selected by the
/// real `output_sample_rate`'s bucket at load time) before its Snake activation.
///
/// <para><b>Update, 2026-09-07</b>: the ENCODER path (<see cref="Encode"/>) is now also ported,
/// for voice cloning / reference-audio conditioning (VoxCPM2's `VoxCPM2PromptPrefillRuntime`'s
/// remaining real gap). Real, NOT symmetric with the decoder: `EncoderRates=[2,5,8,8]` (4 stages)
/// vs `DecoderRates=[8,6,5,2,2,2]` (6 stages), confirmed from the real checkpoint's own embedded
/// `config.json`, not assumed. The encoder's real forward pass has no separate sampling/logvar
/// branch -- it's a deterministic mean-only path (`fc_mu` directly, no Tanh at the end either,
/// unlike the decoder).</para>
///
/// <para><b>Real per-stage math</b>: `decoder.model.0` (depthwise conv, k=7, causal) -&gt;
/// `decoder.model.1` (pointwise conv, k=1) -&gt; N decoder blocks (`sr_cond` FiLM -&gt; Snake -&gt;
/// causal `ConvTranspose1d` upsample (kernel `2*stride`, TRUNCATED to keep only the first
/// `steps*stride` output samples -- the real causal trick: a real, unclamped transpose-conv
/// produces `(steps-1)*stride+kernel` samples, of which only the causal prefix is kept) -&gt; 3x
/// residual units (dilations 1/3/9: Snake -&gt; depthwise causal conv k=7 -&gt; Snake -&gt; pointwise
/// conv k=1 -&gt; residual add)) -&gt; final Snake -&gt; causal conv k=7 (channels-&gt;1) -&gt; Tanh.</para>
/// </summary>
public static class VoxCpm2AudioVaeDecoder
{
    private static void ApplySrCondition(float[] x, int channels, int t, float[] scale, float[] bias) =>
        Parallel.For(0, channels, c =>
        {
            float s = scale[c];
            float b = bias[c];
            int baseIdx = c * t;
            for (int i = 0; i < t; i++) x[baseIdx + i] = x[baseIdx + i] * s + b;
        });

    /// <summary>Real causal-padded Conv1d: left-pads by `(kernel-1)*dilation` (stride is always 1 in this decode-only path), then a
    /// standard valid convolution. Output length equals input length. The full (non-depthwise) form runs on the shared kernel.</summary>
    private static float[] CausalConv1d(float[] x, int t, VoxCpm2Conv1dWeights w, int dilation)
    {
        var output = new float[w.OutChannels * t];
        CausalConv1d(x, t, w, dilation, output);
        return output;
    }

    /// <summary>As the allocating form, into the start of <paramref name="output"/>.</summary>
    private static void CausalConv1d(float[] x, int t, VoxCpm2Conv1dWeights w, int dilation, float[] output)
    {
        int leftPad = (w.Kernel - 1) * dilation;
        if (w.Depthwise) HifiGanKernels.DepthwiseConv1dPadded(x, w.OutChannels, t, w.Weight, w.Bias, w.Kernel, dilation, leftPad, output);
        else HifiGanKernels.Conv1dPadded(x, w.InChannels, t, w.Weight, w.Bias, w.OutChannels, w.Kernel, dilation, leftPad, output);
    }

    /// <summary>Real causal ConvTranspose1d: computes the full (unclamped) transpose-conv output
    /// of length `(t-1)*stride+kernel`, then keeps only the first `t*stride` samples (the causal
    /// prefix) -- matches `causal_conv_transpose1d`'s `ggml_view_3d` truncation exactly.</summary>
    private static float[] CausalConvTranspose1d(float[] x, int t, VoxCpm2ConvTranspose1dWeights w, int stride) =>
        HifiGanKernels.ConvTranspose1dWindow(x, w.InChannels, t, w.Weight, w.Bias, w.OutChannels, w.Kernel, stride, skip: 0, outT: t * stride);

    /// <summary>Two arrays as large as the largest step, used by every residual unit: with a new array for each step seven seconds of sound took 3 GB of them.</summary>
    private sealed class Scratch
    {
        private float[] _a = [], _b = [];
        public (float[] A, float[] B) Get(int length)
        {
            if (_a.Length < length) (_a, _b) = (new float[length], new float[length]);
            return (_a, _b);
        }
    }

    /// <summary>Adds the unit's output to <paramref name="x"/> in place.</summary>
    private static void ResidualUnit(float[] x, int channels, int t, VoxCpm2ResidualUnitWeights w, int dilation, Scratch scratch)
    {
        var (a, b) = scratch.Get(channels * t);
        SnakeKernels.Channels(x, a, w.Snake1Alpha, channels, t);
        CausalConv1d(a, t, w.Conv1, dilation, b);
        SnakeKernels.Channels(b, b, w.Snake2Alpha, channels, t);
        CausalConv1d(b, t, w.Conv2, dilation: 1, a);
        TensorPrimitives.Add(x.AsSpan(0, channels * t), a.AsSpan(0, channels * t), x);
    }

    private static (float[] Data, int T) EncoderBlock(float[] x, int t, VoxCpm2EncoderBlockWeights w, bool roundsUp, Scratch scratch)
    {
        ResidualUnit(x, w.InputChannels, t, w.Res[0], dilation: 1, scratch);
        ResidualUnit(x, w.InputChannels, t, w.Res[1], dilation: 3, scratch);
        ResidualUnit(x, w.InputChannels, t, w.Res[2], dilation: 9, scratch);
        SnakeKernels.Channels(x, x, w.SnakeAlpha, w.InputChannels, t);

        // The reference pads a causal convolution on the left by 2 * padding - output padding, with padding = (stride + 1) / 2 and output padding = stride % 2, which the first VoxCPM leaves out.
        int leftPad = (w.Stride + 1) / 2 * 2 - (roundsUp ? 0 : w.Stride % 2), outT = (t + leftPad - w.Downsample.Kernel) / w.Stride + 1;
        x = HifiGanKernels.Conv1dStrided(x, w.Downsample.InChannels, t, w.Downsample.Weight, w.Downsample.Bias, w.Downsample.OutChannels, w.Downsample.Kernel, w.Stride, 1, leftPad, outT);
        return (x, outT);
    }

    /// <summary>
    /// Encodes mono float32 PCM (real `[1, samples]`, at the
    /// 16 kHz the encoder takes) into `[LatentDim, frames]` channel-major continuous latent features
    /// -- real `encoder.block.0` (first conv, k=7) -&gt; N encoder blocks (3x residual units
    /// (dilations 1/3/9) -&gt; Snake -&gt; causal STRIDED conv downsample, kernel `2*stride`) -&gt;
    /// `encoder.fc_mu` (k=3) -- the real deterministic mean-only path (`encode_prompt_audio`'s
    /// own real forward pass has no separate sampling/logvar branch, confirmed from
    /// `audiovae.cpp`).
    /// </summary>
    public static float[] Encode(VoxCpm2AudioVaeConfig config, VoxCpm2AudioVaeDecoderWeights w, float[] pcm)
    {
        int samples = pcm.Length;
        var x = CausalConv1d(pcm, samples, w.EncoderFirst, dilation: 1);
        int curT = samples;
        var scratch = new Scratch();
        foreach (var block in w.EncoderBlocks)
        {
            (x, curT) = EncoderBlock(x, curT, block, config.RoundsEncoderPaddingUp, scratch);
        }
        // Real fc_mu: kernel=3, stride=1 causal conv (padding = (kernel-1)/2 = 1, no output
        // padding) -- same formula as the residual units' own convs, output length unchanged.
        return CausalConv1d(x, curT, w.EncoderFcMu, dilation: 1);
    }

    private static (float[] Data, int T) DecoderBlock(float[] x, int t, VoxCpm2DecoderBlockWeights w, Scratch scratch)
    {
        ApplySrCondition(x, w.InputChannels, t, w.SrCondScale, w.SrCondBias);
        SnakeKernels.Channels(x, x, w.SnakeAlpha, w.InputChannels, t);
        x = CausalConvTranspose1d(x, t, w.Upsample, w.Stride);
        int outT = t * w.Stride;

        ResidualUnit(x, w.OutputChannels, outT, w.Res[0], dilation: 1, scratch);
        ResidualUnit(x, w.OutputChannels, outT, w.Res[1], dilation: 3, scratch);
        ResidualUnit(x, w.OutputChannels, outT, w.Res[2], dilation: 9, scratch);
        return (x, outT);
    }

    /// <summary>
    /// Decodes `[latentDim, frames]` channel-major continuous latent features into mono float32
    /// PCM at the checkpoint's real `output_sample_rate` (post-Tanh, range [-1, 1]).
    /// </summary>
    public static float[] Decode(VoxCpm2AudioVaeConfig config, VoxCpm2AudioVaeDecoderWeights w, float[] latentChannelMajor, int frames)
    {
        var x = CausalConv1d(latentChannelMajor, frames, w.DecoderFirstDepthwise, dilation: 1);
        x = CausalConv1d(x, frames, w.DecoderFirstPointwise, dilation: 1);

        int curT = frames;
        var scratch = new Scratch();
        foreach (var block in w.DecoderBlocks)
            (x, curT) = DecoderBlock(x, curT, block, scratch);

        int finalChannels = config.DecoderDim >> config.DecoderRates.Length;
        SnakeKernels.Channels(x, x, w.DecoderFinalSnakeAlpha, finalChannels, curT);
        var pcm = CausalConv1d(x, curT, w.DecoderFinalConv, dilation: 1);

        for (int i = 0; i < pcm.Length; i++) pcm[i] = MathF.Tanh(pcm[i]);
        return pcm;
    }
}
