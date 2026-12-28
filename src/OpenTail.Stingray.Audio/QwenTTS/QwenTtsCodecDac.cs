
namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>
/// Real forward pass for the Qwen3-TTS 12Hz codec's DAC decoder chain: causal pre-conv (k=7,
/// 1024-&gt;1536) -&gt; 4 real `DecoderBlock`s (SnakeBeta -&gt; causal `ConvTranspose1d`(kernel=2×rate)
/// -&gt; 3x `ResidualUnit`) -&gt; final SnakeBeta -&gt; final causal conv (96-&gt;1, k=7) -&gt; clamp(-1,1).
/// Transcribed from the real official DAC decoder / local `examples/qwentts.cpp`'s
/// `dac-decoder-v2.h`.
/// </summary>
public static class QwenTtsCodecDac
{
    /// <summary>input: [T][1024] (post-upsample codec latents). output: raw waveform samples (mono).</summary>
    public static float[] Forward(QwenTtsCodecDacWeights w, float[][] input)
    {
        var x = CausalConv1d(input, w.PreConvWeightT, w.PreConvBias, inCh: 1024, outCh: 1536, kernel: 7, dilation: 1);

        for (int b = 0; b < 4; b++)
            x = DecoderBlock(x, w.Blocks[b], QwenTtsCodecDacWeights.Channels[b], QwenTtsCodecDacWeights.Channels[b + 1], QwenTtsCodecDacWeights.Rates[b]);

        SnakeBeta(x, w.FinalSnakeAlpha, w.FinalSnakeBeta, output: x);
        var wav2d = CausalConv1d(x, w.FinalConvWeightT, w.FinalConvBias, inCh: 96, outCh: 1, kernel: 7, dilation: 1);

        var wav = new float[wav2d.Length];
        for (int i = 0; i < wav.Length; i++) wav[i] = Math.Clamp(wav2d[i][0], -1f, 1f);
        return wav;
    }

    internal static float[][] DecoderBlockForTest(float[][] x, QwenTtsCodecDacBlockWeights w, int inCh, int outCh, int rate) => DecoderBlock(x, w, inCh, outCh, rate);

    internal static float[][] CausalConv1dForTest(float[][] input, float[] weight, float[] bias, int inCh, int outCh, int kernel, int dilation)
    {
        var wt = QwenTtsCodecDacWeights.TransposeConvWeight(weight, inCh, outCh, kernel);
        return CausalConv1d(input, wt, bias, inCh, outCh, kernel, dilation);
    }

    private static float[][] DecoderBlock(float[][] x, QwenTtsCodecDacBlockWeights w, int inCh, int outCh, int rate)
    {
        var snaked = SnakeBeta(x, w.SnakeAlpha, w.SnakeBeta);
        var up = CausalConvTranspose1d(snaked, w.ConvTWeightT, w.ConvTBias, inCh, outCh, kernel: 2 * rate, stride: rate);

        float[][]? activation = null;
        // The last two blocks have the longest time axes. Their units can overwrite
        // the same seven-tap output rows after each one-tap convolution consumes them.
        float[][]? convOutput = outCh is 192 or 96 ? new float[up.Length][] : null;
        int[] dilations = [1, 3, 9];
        for (int i = 0; i < 3; i++)
        {
            var unit = w.Res[i];
            activation = SnakeBeta(up, unit.Act1Alpha, unit.Act1Beta, output: activation);
            ResidualUnit(up, activation, unit, outCh, dilations[i], convOutput);
        }
        return up;
    }

    private static void ResidualUnit(float[][] x, float[][] activation, QwenTtsCodecResidualUnitWeights w,
        int ch, int dilation, float[][]? convOutput)
    {
        var y = QwenTtsCodecConv.Causal(activation, w.Conv1WeightT, w.Conv1Bias,
            inCh: ch, outCh: ch, kernel: 7, dilation: dilation, destination: convOutput);
        SnakeBeta(y, w.Act2Alpha, w.Act2Beta, output: y);
        QwenTtsCodecConv.Causal(y, w.Conv2WeightT, w.Conv2Bias,
            inCh: ch, outCh: ch, kernel: 1, dilation: 1, residual: x);
    }

    /// <summary>Real SnakeBeta: stored alpha/beta are EXPONENTIATED before use (known porting trap): x + (1/beta_exp) * sin(alpha_exp*x)^2.</summary>
    private static float[][] SnakeBeta(float[][] x, float[] alpha, float[] beta, float[][]? output = null)
    {
        int t = x.Length;
        int ch = alpha.Length;
        var alphaExp = new float[ch];
        var scale = new float[ch];
        for (int c = 0; c < ch; c++)
        {
            alphaExp[c] = MathF.Exp(alpha[c]);
            scale[c] = 1f / (MathF.Exp(beta[c]) + 1e-9f);
        }

        output ??= new float[t][];
        Parallel.For(0, t, ti =>
        {
            var row = output[ti] ??= new float[ch];
            Cpu.SnakeKernels.Run(x[ti].AsSpan(0, ch), row, alphaExp, scale);
        });
        return output;
    }

    private static float[][] CausalConv1d(float[][] input, float[] weightT, float[] bias, int inCh, int outCh, int kernel, int dilation) =>
        QwenTtsCodecConv.Causal(input, weightT, bias, inCh, outCh, kernel, dilation);

    private static float[][] CausalConvTranspose1d(float[][] input, float[] weightT, float[] bias, int inCh, int outCh, int kernel, int stride) =>
        QwenTtsCodecConv.Transposed(input, weightT, bias, inCh, outCh, kernel, stride);
}
