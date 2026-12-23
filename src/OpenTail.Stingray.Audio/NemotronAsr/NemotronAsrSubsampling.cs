
namespace OpenTail.Stingray.Audio.NemotronAsr;

/// <summary>
/// Nemotron 3.5 ASR's `dw_striding` 8x subsampling front-end. Transcribed directly from
/// `examples/audio.cpp/src/models/nemotron_asr/encoder.cpp`'s offline (non-streaming) graph-build
/// path (`causal_conv_output_dim`/`pad_causal_2d`, lines ~35-71 and ~533-604) -- NOT guessed, and
/// notably NOT a "same"-padded front end like <see cref="Parakeet.ParakeetConformerEncoder"/>'s:
/// real kernel=3, stride=2 (3 stages, 8x total), but padding is ASYMMETRIC CAUSAL on BOTH the time
/// AND frequency axes at every stage (`pad_left = kernel-1 = 2`, `pad_right = stride-1 = 1`) --
/// the reference's own `pad_causal_2d` pads freq exactly the same way as time, a real difference
/// from a naive "pad=1 symmetric" assumption. Real stage sequence: full Conv2d(1-&gt;256,k3,s2,bias)
/// -&gt; ReLU -&gt; [DepthwiseConv2d(256,k3,s2,bias) -&gt; pointwise Conv2d(256-&gt;256,k1,bias) -&gt; ReLU] x2
/// -&gt; transpose(0,2,1,3)+reshape to `[1, framesOut, 256*featOut]` -&gt; Linear(256*featOut -&gt; 1024,
/// bias). The reference asserts `featOut == 17` (`256*17 = 4352 == pre_encode.out.weight`'s real
/// input dim) for its real 128-mel input -- this port's own formula must reproduce that.
/// </summary>
public static class NemotronAsrSubsampling
{
    /// <summary>
    /// mel is frame-major [T, NumMels] (row-major, mel[t*NumMels+f]) as produced by
    /// <see cref="NemotronAsrMelExtractor"/>. Returns per-frame subsampled hidden states
    /// [TEnc][HiddenDim] and the resulting frame count.
    /// </summary>
    public static (float[][] X, int TEnc) Forward(NemotronAsrWeights w, float[] mel, int tMel)
    {
        int nMels = w.FeatIn;
        int c = w.SubsampleChannels;
        const int k = 3, s = 2;

        var stage0 = ConformerKernels.Conv2d(mel, 1, tMel, nMels, w.PreConv0Weight, w.PreConv0Bias, c, k, s, pad: k - 1, padEnd: s - 1, out int h1, out int w1);
        ReluInPlace(stage0);

        var stage1dw = ConformerKernels.DepthwiseConv2d(stage0, c, h1, w1, w.PreConv2Weight, w.PreConv2Bias, k, s, pad: k - 1, padEnd: s - 1, out int h2, out int w2);
        var stage1 = Pointwise(stage1dw, c, h2 * w2, w.PreConv3Weight, w.PreConv3Bias);
        ReluInPlace(stage1);

        var stage2dw = ConformerKernels.DepthwiseConv2d(stage1, c, h2, w2, w.PreConv5Weight, w.PreConv5Bias, k, s, pad: k - 1, padEnd: s - 1, out int h3, out int w3);
        var stage2 = Pointwise(stage2dw, c, h3 * w3, w.PreConv6Weight, w.PreConv6Bias);
        ReluInPlace(stage2);

        // permute(0,2,1,3) + flatten: feature[k] = channel*W3 + freq_w (channel-major), matching
        // Parakeet's own equivalent reshape (same GGUF ne=[KW,KH,Cin,Cout] convention).
        int flatDim = c * w3;
        int expectedFlatDim = w.PreOutWeight.Length / w.HiddenDim;
        if (flatDim != expectedFlatDim)
            throw new InvalidOperationException($"Nemotron ASR subsampling frequency dim mismatch: computed {w3} (flatDim={flatDim}), but pre_encode.out.weight expects flatDim={expectedFlatDim} (reference asserts featOut=17 for 128 mels).");
        var flat = new float[h3][];
        for (int t = 0; t < h3; t++)
        {
            var row = new float[flatDim];
            for (int ch = 0; ch < c; ch++)
                for (int fw = 0; fw < w3; fw++)
                    row[ch * w3 + fw] = stage2[ch * h3 * w3 + t * w3 + fw];
            flat[t] = row;
        }

        return (DenseKernels.LinearBatchedRows(flat, w.PreOutWeight, w.PreOutBias, flatDim, w.HiddenDim), h3);
    }

    /// <summary>1x1 convolution: every place of the image is one time step.</summary>
    private static float[] Pointwise(float[] x, int channels, int size, float[] weight, float[] bias) =>
        HifiGanKernels.Conv1dPadded(x, channels, size, weight, bias, channels, kernel: 1, dilation: 1, pad: 0);

    private static void ReluInPlace(float[] x)
    {
        TensorPrimitives.Max((ReadOnlySpan<float>)x, 0f, x);
    }
}
