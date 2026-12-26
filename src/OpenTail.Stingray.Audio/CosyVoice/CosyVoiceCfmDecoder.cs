
namespace OpenTail.Stingray.Audio.CosyVoice;

/// <summary>
/// CosyVoice2's CFM (Conditional Flow Matching) flow-decoder: `cosyvoice.flow.flow_matching.
/// CausalConditionalCFM` wrapped around the real `CausalConditionalDecoder` estimator (see
/// <see cref="CosyVoiceCfmDecoderWeights"/> for the full architectural derivation). Turns
/// [mu, spk-embedding] conditioning (from <see cref="CosyVoiceFlowEncoder"/>) plus gaussian
/// noise into a mel-spectrogram via a real 10-step Euler ODE solve over the real cosine
/// schedule `t_span[i] = 1 - cos(0.05*pi*i)` -- the SAME schedule already confirmed real and
/// golden-verified for CosyVoice3's DiT estimator (`CausalConditionalCFM::build_cgraph_one_step`
/// in `examples/cosyvoice.cpp`, and this checkpoint's own real yaml: `solver: euler,
/// t_scheduler: cosine`). Unlike Chatterbox's meanflow-distilled 2-step solver (which embeds
/// BOTH t and a target r and mixes them), this checkpoint's `time_mlp` has no mixer tensor at
/// all -- standard single-timestep flow matching, confirmed by the real checkpoint's tensor
/// list (only `time_mlp.linear_1/2`, no `time_embed_mixer`).
///
/// The prompt mel occupies the fourth input channel group. Inference uses the checkpoint's
/// classifier-free guidance rate of 0.7, combining conditional and unconditional estimates.
/// </summary>
public static class CosyVoiceCfmDecoder
{
    /// <param name="cond">Optional channel-first [mel, t] prompt-mel conditioning: real CosyVoice2
    /// `flow.inference` builds `conds = zeros(mel_len1 + mel_len2)` and fills the first `mel_len1`
    /// frames with the reference prompt's mel. Null (all zeros) for prompt-less synthesis.</param>
    public static float[] Generate(CosyVoiceCfmDecoderWeights w, float[] mu, float[] spkEmbed, int t, Random rng, int nSteps = 10, float[]? cond = null)
    {
        const int mel = CosyVoiceCfmDecoderWeights.OutChannels;

        var x = new float[mel * t];
        for (int i = 0; i < x.Length; i++) x[i] = SampleGaussian(rng);

        cond ??= new float[mel * t];
        if (cond.Length != mel * t) throw new ArgumentException($"cond must be [{mel}, {t}] channel-first.");

        var tSpan = CosineSchedule(nSteps);
        var zeroMu = new float[mu.Length];
        var zeroCond = new float[cond.Length];
        var zeroSpeaker = new float[spkEmbed.Length];

        for (int step = 0; step < nSteps; step++)
        {
            float tCur = tSpan[step];
            var timeEmb = TimeEmbed(w, tCur);
            var dxdt = CfmUNetKernels.RunEstimator(
                w.DownStage, (IUnetStageWeights[])w.MidStages, w.UpStage,
                w.FinalBlockConvWeight, w.FinalBlockConvBias, w.FinalBlockLnWeight, w.FinalBlockLnBias,
                w.FinalProjWeight, w.FinalProjBias,
                x, mu, cond, spkEmbed, timeEmb,
                t, mel, CosyVoiceCfmDecoderWeights.Channels, CosyVoiceCfmDecoderWeights.NumHeads, CosyVoiceCfmDecoderWeights.HeadDim);
            var unconditional = CfmUNetKernels.RunEstimator(
                w.DownStage, (IUnetStageWeights[])w.MidStages, w.UpStage,
                w.FinalBlockConvWeight, w.FinalBlockConvBias, w.FinalBlockLnWeight, w.FinalBlockLnBias,
                w.FinalProjWeight, w.FinalProjBias,
                x, zeroMu, zeroCond, zeroSpeaker, timeEmb,
                t, mel, CosyVoiceCfmDecoderWeights.Channels, CosyVoiceCfmDecoderWeights.NumHeads, CosyVoiceCfmDecoderWeights.HeadDim);
            ApplyGuidance(dxdt, unconditional);
            float dt = tSpan[step + 1] - tCur;
            for (int i = 0; i < x.Length; i++) x[i] += dt * dxdt[i];
        }

        return x;
    }

    internal static float[] CosineSchedule(int steps)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        var times = new float[steps + 1];
        for (int i = 0; i <= steps; i++)
            times[i] = 1f - MathF.Cos(0.5f * MathF.PI * i / steps);
        return times;
    }

    internal static void ApplyGuidance(float[] conditional, float[] unconditional)
    {
        const float rate = 0.7f;
        if (conditional.Length != unconditional.Length) throw new ArgumentException("Estimator shapes must match.");
        for (int i = 0; i < conditional.Length; i++)
            conditional[i] = (1f + rate) * conditional[i] - rate * unconditional[i];
    }

    private static float SampleGaussian(Random rng)
    {
        double u1 = Math.Max(1e-12, rng.NextDouble());
        double u2 = rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    /// <summary>SinusoidalPosEmb(320) -> Linear(320,1024)+SiLU+Linear(1024,1024) (decoder.py's `self.time_mlp`, standard single-timestep flow matching -- no meanflow mixer in this checkpoint).</summary>
    private static float[] TimeEmbed(CosyVoiceCfmDecoderWeights w, float t)
    {
        var raw = CfmUNetKernels.SinusoidalPosEmb(t, CosyVoiceCfmDecoderWeights.InChannels);
        var h = Linear(raw, w.TimeMlpLinear1Weight, w.TimeMlpLinear1Bias, CosyVoiceCfmDecoderWeights.InChannels, CosyVoiceCfmDecoderWeights.Channels * 4);
        DenseKernels.SiluInPlace(h);
        return Linear(h, w.TimeMlpLinear2Weight, w.TimeMlpLinear2Bias, CosyVoiceCfmDecoderWeights.Channels * 4, CosyVoiceCfmDecoderWeights.Channels * 4);
    }

    private static unsafe float[] Linear(float[] input, float[] weight, float[] bias, int inDim, int outDim)
    {
        var output = new float[outDim];
        fixed (float* w = weight, x = input, y = output)
        {
            Cpu.SimdKernels.MatVecF32(y, w, x, outDim, inDim);
        }
        for (int o = 0; o < outDim; o++) output[o] += bias[o];
        return output;
    }
}
