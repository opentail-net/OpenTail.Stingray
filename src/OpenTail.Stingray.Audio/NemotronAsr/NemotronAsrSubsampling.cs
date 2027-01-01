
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
        const int kernel = 3, stride = 2;
        var rows = ConformerKernels.Subsample(mel, tMel, w.FeatIn, new(w.PreConv0Weight, w.PreConv0Bias, w.PreConv2Weight, w.PreConv2Bias, w.PreConv3Weight, w.PreConv3Bias,
            w.PreConv5Weight, w.PreConv5Bias, w.PreConv6Weight, w.PreConv6Bias), HifiGanKernels.ReluInPlace, pad: kernel - 1, padEnd: stride - 1, out int frames);
        int width = rows.Length / frames, expected = w.PreOutWeight.Length / w.HiddenDim;
        if (width != expected)
            throw new InvalidOperationException($"Nemotron ASR: the subsampling gives {width} values per frame, but pre_encode.out.weight takes {expected} (256 channels of 17 for 128 mels).");
        return (DenseKernels.LinearBatchedRows(rows, frames, w.PreOutWeight, w.PreOutBias, width, w.HiddenDim), frames);
    }
}
