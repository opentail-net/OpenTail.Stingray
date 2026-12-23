using OpenTail.Stingray.Cpu;

using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.Parler;

/// <summary>
/// Real DAC (Descript Audio Codec) decoder forward pass for Parler-TTS's `audio_encoder`,
/// transcribed directly from the real `descript-audio-codec` Python package (`dac/model/dac.py`,
/// `dac/nn/quantize.py`, fetched via `pip download descript-audio-codec --no-deps`) -- see
/// <see cref="DacWeights"/>'s doc comment for the full derivation.
///
/// <para><b>Two real differences from <see cref="Orpheus.SnacDecoder"/>, do not reuse that
/// class's kernels blindly</b>: (1) DAC's `ResidualUnit` uses FULL (non-depthwise) `Conv1d` --
/// the real `WNConv1d(dim,dim,kernel=7,dilation=dilation,padding=pad)` call has no `groups`
/// parameter at all, unlike SNAC's depthwise convention. (2) DAC's quantizer sums all 9
/// codebooks' contributions at the SAME time resolution (`from_codes`: `sum(out_proj(codebook[i]
/// [codes[i]]))`, no `repeat_interleave`/stride step) -- there is no SNAC-style hierarchical
/// 1/2/4-rate split here, every codebook stream must already be the same length.</para>
///
/// <para>Real per-layer math (same shape as SNAC otherwise): `Decoder.forward`: one plain FULL
/// conv (latent_dim -&gt; decoder_dim, k=7) -&gt; 4x `DecoderBlock` (`Snake1d` -&gt;
/// `ConvTranspose1d` upsample (real rates `[8,8,4,2]`) -&gt; 3x `ResidualUnit` dilations 1/3/9,
/// each: `Snake1d` -&gt; FULL dilated conv (k=7) -&gt; `Snake1d` -&gt; FULL conv (k=1) -&gt;
/// residual) -&gt; final `Snake1d` -&gt; FULL conv (channels-&gt;1, k=7) -&gt; `Tanh`. No
/// `NoiseBlock` anywhere in real DAC (unlike SNAC) -- nothing to no-op here.</para>
/// </summary>
public static class DacDecoder
{
    private static float[] Snake1d(float[] x, int channels, int t, float[] alpha)
    {
        var output = new float[x.Length];
        SnakeKernels.Channels(x, output, alpha, channels, t);
        return output;
    }

    private static float[] ResidualUnit(float[] x, int channels, int t, DacResidualUnitWeights w, int dilation)
    {
        var y = Snake1d(x, channels, t, w.Alpha0);
        y = HifiGanKernels.Conv1dDilated(y, channels, t, w.Conv0Weight, w.Conv0Bias, channels, kernel: 7, dilation);
        y = Snake1d(y, channels, t, w.Alpha1);
        y = HifiGanKernels.Conv1dSamePad(y, channels, t, w.Conv1Weight, w.Conv1Bias, channels, kernel: 1);

        var output = new float[y.Length];
        for (int i = 0; i < y.Length; i++) output[i] = x[i] + y[i];
        return output;
    }

    private static (float[] Data, int T) DecoderBlock(float[] x, int inCh, int outCh, int t, DacDecoderBlockWeights w, int stride)
    {
        var y = Snake1d(x, inCh, t, w.Alpha);
        int kernel = 2 * stride;
        int padding = (int)MathF.Ceiling(stride / 2f);
        var up = HifiGanKernels.ConvTranspose1dCropped(y, inCh, t, w.UpWeight, w.UpBias, outCh, kernel, stride, padding);
        int outT = (t - 1) * stride - 2 * padding + kernel;

        var cur = up;
        cur = ResidualUnit(cur, outCh, outT, w.Res[0], dilation: 1);
        cur = ResidualUnit(cur, outCh, outT, w.Res[1], dilation: 3);
        cur = ResidualUnit(cur, outCh, outT, w.Res[2], dilation: 9);
        return (cur, outT);
    }

    /// <summary>Real `ResidualVectorQuantize.from_codes`: per-quantizer embedding lookup -> out_proj (pointwise conv) -> sum across all 9 quantizers at the SAME time resolution (no upsampling, unlike SNAC).</summary>
    public static float[] QuantizerFromCodes(DacWeights w, int[][] codes)
    {
        int t = codes[0].Length;
        var zq = new float[DacWeights.LatentDim * t];

        for (int qi = 0; qi < w.Quantizers.Length; qi++)
        {
            var q = w.Quantizers[qi];

            var embed = new float[DacWeights.CodebookDim * t];
            for (int ti = 0; ti < t; ti++)
            {
                int rawCode = codes[qi][ti];
                int code = (uint)rawCode < (uint)DacWeights.CodebookSize ? rawCode : 0;
                int cbBase = code * DacWeights.CodebookDim;
                for (int d = 0; d < DacWeights.CodebookDim; d++)
                    embed[d * t + ti] = q.Codebook[cbBase + d];
            }

            var proj = HifiGanKernels.Conv1dSamePad(embed, DacWeights.CodebookDim, t, q.OutProjWeight, q.OutProjBias, DacWeights.LatentDim, kernel: 1);
            for (int i = 0; i < zq.Length; i++) zq[i] += proj[i];
        }

        return zq;
    }

    /// <summary>Full real decode: 9 codebook streams (same time resolution) -> quantizer.from_codes -> Decoder.forward -> mono float32 PCM at 44.1kHz, range [-1, 1] (post-Tanh).</summary>
    public static float[] Decode(DacWeights w, int[][] codes)
    {
        var zq = QuantizerFromCodes(w, codes);
        int t = codes[0].Length;

        var x = HifiGanKernels.Conv1dSamePad(zq, DacWeights.LatentDim, t, w.In0Weight, w.In0Bias, DacWeights.DecoderDim, kernel: 7);

        int ch = DacWeights.DecoderDim;
        int curT = t;
        for (int i = 0; i < DacWeights.DecoderRates.Length; i++)
        {
            int outCh = ch / 2;
            (x, curT) = DecoderBlock(x, ch, outCh, curT, w.DecBlocks[i], DacWeights.DecoderRates[i]);
            ch = outCh;
        }

        x = Snake1d(x, ch, curT, w.OutAlpha);
        var pcm = HifiGanKernels.Conv1dSamePad(x, ch, curT, w.OutWeight, w.OutBias, 1, kernel: 7);

        for (int i = 0; i < pcm.Length; i++) pcm[i] = MathF.Tanh(pcm[i]);
        return pcm;
    }
}
