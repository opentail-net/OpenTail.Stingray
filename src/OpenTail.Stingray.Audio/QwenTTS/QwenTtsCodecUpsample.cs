using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>
/// Real weights for one Qwen3-TTS 12Hz codec upsample stage (`tok_dec.upsample.{0,1}.*`): a
/// causal `ConvTranspose1d(kernel=2,stride=2)` followed by a real `ConvNeXtBlock`. Two stages
/// total (`upsampling_ratios=[2,2]`), 4x temporal upsampling before the DAC decoder chain.
/// </summary>
public sealed class QwenTtsCodecUpsampleWeights
{
    public const int Channels = 1024;
    public const int ConvKernel = 2;
    public const int ConvStride = 2;
    public const int DwKernel = 7;
    public const int Expansion = 4096; // Channels * 4

    public float[] ConvWeight { get; } // real ConvTranspose1d native [in,out,kernel]
    public float[] ConvWeightT { get; } // pre-transposed [in,kernel,out]
    public float[] ConvBias { get; }
    public float[] DwConvWeight { get; } // real depthwise [channels,1,kernel]
    public float[] DwConvBias { get; }
    public float[] NormWeight { get; }
    public float[] NormBias { get; }
    public float[] PwConv1Weight { get; } // Linear dim->4dim, native [out,in]
    public float[] PwConv1Bias { get; }
    public float[] PwConv2Weight { get; } // Linear 4dim->dim
    public float[] PwConv2Bias { get; }
    public float[] Gamma { get; } // real LEARNED LayerScale (initialized 1e-6, read from checkpoint)

    public QwenTtsCodecUpsampleWeights(GgufModel model, int stage)
    {
        string p = $"tok_dec.upsample.{stage}";
        ConvWeight = GetF32(model, $"{p}.conv.weight");
        ConvWeightT = TransposeConvTWeight(ConvWeight, Channels, Channels, ConvKernel);
        ConvBias = GetF32(model, $"{p}.conv.bias");
        DwConvWeight = GetF32(model, $"{p}.dwconv.weight");
        DwConvBias = GetF32(model, $"{p}.dwconv.bias");
        NormWeight = GetF32(model, $"{p}.norm.weight");
        NormBias = GetF32(model, $"{p}.norm.bias");
        PwConv1Weight = GetF32(model, $"{p}.pwconv1.weight");
        PwConv1Bias = GetF32(model, $"{p}.pwconv1.bias");
        PwConv2Weight = GetF32(model, $"{p}.pwconv2.weight");
        PwConv2Bias = GetF32(model, $"{p}.pwconv2.bias");
        Gamma = GetF32(model, $"{p}.gamma");
    }

    public static float[] TransposeConvTWeight(float[] weight, int inCh, int outCh, int kernel)
    {
        int rowLen = kernel * outCh;
        var weightT = new float[inCh * rowLen];
        for (int ic = 0; ic < inCh; ic++)
        {
            int wIcBase = ic * outCh * kernel;
            int wtIcBase = ic * rowLen;
            for (int oc = 0; oc < outCh; oc++)
                for (int k = 0; k < kernel; k++)
                    weightT[wtIcBase + k * outCh + oc] = weight[wIcBase + oc * kernel + k];
        }
        return weightT;
    }

    private static float[] GetF32(GgufModel model, string name)
    {
        var info = model.FindTensor(name) ?? throw new InvalidDataException($"QwenTTS codec GGUF missing required tensor '{name}'.");
        var bytes = model.GetTensorData(info);
        var dst = new float[info.ElementCount];
        Dequantize.ToFloat32(bytes, dst, info.DType, info.ElementCount);
        return dst;
    }
}

/// <summary>
/// Real forward for one upsample stage, transcribed from the real official
/// `Qwen3TTSTokenizerV2ConvNeXtBlock`/`Qwen3TTSTokenizerV2CausalTransConvNet` (cross-checked
/// against the equivalent, already golden-verified pattern in this project's
/// `FishSpeechCodec.CausalConvTranspose1d` -- same real `kernel=stride` case, crop=0).
/// </summary>
public static class QwenTtsCodecUpsample
{
    public static float[][] Forward(QwenTtsCodecUpsampleWeights w, float[][] input)
    {
        var upsampled = CausalConvTranspose1d(input, w.ConvWeightT, w.ConvBias);
        return ConvNeXtBlock(upsampled, w);
    }

    /// <summary>Real causal ConvTranspose1d(kernel=stride=2): crop = kernel-stride = 0 (no crop needed) -- same real formula already proven for Fish Speech's codec upsample stages (also kernel=stride).</summary>
    private static float[][] CausalConvTranspose1d(float[][] input, float[] weightT, float[] bias) =>
        QwenTtsCodecConv.Transposed(input, weightT, bias, QwenTtsCodecUpsampleWeights.Channels, QwenTtsCodecUpsampleWeights.Channels,
            QwenTtsCodecUpsampleWeights.ConvKernel, QwenTtsCodecUpsampleWeights.ConvStride);

    private static float[][] ConvNeXtBlock(float[][] x, QwenTtsCodecUpsampleWeights w)
    {
        int t = x.Length;
        int ch = QwenTtsCodecUpsampleWeights.Channels;
        int hidden = QwenTtsCodecUpsampleWeights.Expansion;
        int dwKernel = QwenTtsCodecUpsampleWeights.DwKernel;
        int padLeft = dwKernel - 1;

        // Depthwise convolution a tap at a time: the weights of one tap, then all channels of the row it reads.
        var taps = new float[dwKernel][];
        for (int k = 0; k < dwKernel; k++)
        {
            taps[k] = new float[ch];
            for (int c = 0; c < ch; c++) taps[k][c] = w.DwConvWeight[c * dwKernel + k]; // depthwise [channels,1,kernel] flat
        }
        var dw = new float[t][];
        Parallel.For(0, t, ti =>
        {
            var row = w.DwConvBias.AsSpan(0, ch).ToArray();
            for (int k = Math.Max(0, padLeft - ti); k < dwKernel; k++)
                TensorPrimitives.MultiplyAdd(x[ti - padLeft + k].AsSpan(0, ch), taps[k], row, row);
            dw[ti] = row;
        });

        // Each row normalised, then both pointwise layers as one product over all rows.
        var normed = new float[t * ch];
        Parallel.For(0, t, ti =>
        {
            var row = dw[ti];
            float mean = 0f;
            for (int c = 0; c < ch; c++) mean += row[c];
            mean /= ch;
            float variance = 0f;
            for (int c = 0; c < ch; c++) { float d = row[c] - mean; variance += d * d; }
            variance /= ch;
            float invStd = 1f / MathF.Sqrt(variance + 1e-6f);

            for (int c = 0; c < ch; c++) normed[ti * ch + c] = (row[c] - mean) * invStd * w.NormWeight[c] + w.NormBias[c];
        });

        var expanded = new float[t * hidden];
        DenseKernels.LinearBatchedNoBias(normed, w.PwConv1Weight, expanded, t, ch, hidden);
        Parallel.For(0, t, ti =>
        {
            var e = expanded.AsSpan(ti * hidden, hidden);
            TensorPrimitives.Add(e, w.PwConv1Bias, e);
            for (int o = 0; o < e.Length; o++) e[o] = Gelu(e[o]);
        });

        var projected = new float[t * ch];
        DenseKernels.LinearBatchedNoBias(expanded, w.PwConv2Weight, projected, t, hidden, ch);
        var output = new float[t][];
        Parallel.For(0, t, ti =>
        {
            var outRow = new float[ch];
            for (int c = 0; c < ch; c++) outRow[c] = x[ti][c] + (w.PwConv2Bias[c] + projected[ti * ch + c]) * w.Gamma[c];
            output[ti] = outRow;
        });
        return output;
    }

    private static float Gelu(float x) => 0.5f * x * (1f + Erf(x / 1.4142135f));

    private static float Erf(float x)
    {
        float sign = MathF.Sign(x);
        x = MathF.Abs(x);
        const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f, a4 = -1.453152027f, a5 = 1.061405429f, p = 0.3275911f;
        float tt = 1f / (1f + p * x);
        float y = 1f - (((((a5 * tt + a4) * tt) + a3) * tt + a2) * tt + a1) * tt * MathF.Exp(-x * x);
        return sign * y;
    }
}
