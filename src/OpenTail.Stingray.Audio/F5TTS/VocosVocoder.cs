
namespace OpenTail.Stingray.Audio.F5TTS;

/// <summary>
/// Real Vocos vocoder (charactr/vocos-mel-24khz) forward pass: VocosBackbone (Conv1d embed +
/// LayerNorm + 8x ConvNeXtBlock + final LayerNorm) + ISTFTHead (Linear -> mag/phase -> centered
/// ISTFT). Ported from the real `vocos` PyPI package's `vocos/models.py` and `vocos/heads.py`,
/// verified against the real PyTorch reference (see scratch-llamacpp-ref/vocos_golden_decode.py).
///
/// Reuses <see cref="F5Kernels"/> (channel-last `[T,D]` primitives, shared with the F5-TTS DiT
/// port -- both operate on the same sequence-major layout).
/// </summary>
public static class VocosVocoder
{
    /// <summary>The sound of EnCodec codes, [codebook][frame]: <see cref="VocosWeights.Hop"/> samples for every frame.</summary>
    public static float[] DecodeCodes(VocosWeights w, int[][] codes)
    {
        int frames = codes[0].Length, dim = w.Inputs;
        if (frames == 0) return [];
        const int bookSize = 1024;
        var features = new float[frames * dim];
        for (int c = 0; c < codes.Length; c++)
            for (int t = 0; t < frames; t++)
            {
                var row = features.AsSpan(t * dim, dim);
                TensorPrimitives.Add(row, w.Codebooks.AsSpan((c * bookSize + codes[c][t]) * dim, dim), row);
            }
        return Decode(w, features, frames);
    }

    /// <summary>mel is channel-last [numFrames, MelDim] (100 channels). Returns mono waveform samples, length (numFrames-1)*HopLength, or a hop more when the frames are not centred.</summary>
    public static float[] Decode(VocosWeights w, float[] mel, int numFrames)
    {
        int dim = w.Hidden;

        var x = F5Kernels.Conv1dSamePad(mel, numFrames, w.Inputs, w.EmbedWeight, w.EmbedBias, dim, kernel: 7);
        x = F5Kernels.LayerNorm(x, numFrames, dim, w.NormWeight, w.NormBias);

        for (int i = 0; i < w.Blocks.Length; i++)
            x = ConvNeXtBlock(x, numFrames, dim, w.Intermediate, w.Blocks[i]);

        x = F5Kernels.LayerNorm(x, numFrames, dim, w.FinalNormWeight, w.FinalNormBias);

        return IstftHead(w, x, numFrames);
    }

    /// <summary>ConvNeXtBlock.forward: residual + gamma * pwconv2(gelu(pwconv1(layernorm(dwconv(x))))).</summary>
    private static float[] ConvNeXtBlock(float[] x, int t, int dim, int inter, VocosConvNeXtBlockWeights bw)
    {
        var h = F5Kernels.DepthwiseConv1dSamePad(x, t, dim, bw.DwConvWeight, bw.DwConvBias, kernel: 7);
        h = F5Kernels.LayerNorm(h, t, dim, bw.NormWeight, bw.NormBias);

        h = F5Kernels.Linear(h, t, dim, bw.PwConv1Weight, bw.PwConv1Bias, inter);
        Cpu.ErfGelu.InPlace(h);
        h = F5Kernels.Linear(h, t, inter, bw.PwConv2Weight, bw.PwConv2Bias, dim);

        var output = new float[x.Length];
        for (int ti = 0; ti < t; ti++)
        {
            int off = ti * dim;
            for (int d = 0; d < dim; d++) output[off + d] = x[off + d] + bw.Gamma[d] * h[off + d];
        }
        return output;
    }

    /// <summary>
    /// ISTFTHead.forward: out = Linear(dim, n_fft+2); split into mag/phase (n_fft/2+1 each);
    /// mag = clip(exp(mag), max=100); S = mag*(cos(phase) + i*sin(phase)); audio = ISTFT(S), centered or not.
    /// </summary>
    private static float[] IstftHead(VocosWeights w, float[] x, int t)
    {
        int nFft = w.Fft;
        int numBins = nFft / 2 + 1;
        int outDim = nFft + 2;

        var proj = F5Kernels.Linear(x, t, w.Hidden, w.HeadOutWeight, w.HeadOutBias, outDim);

        // proj is channel-last [T, n_fft+2]; first half (numBins) = magnitude logits, second half = phase.
        var specReal = new float[t * numBins];
        var specImag = new float[t * numBins];
        for (int ti = 0; ti < t; ti++)
        {
            int off = ti * outDim;
            for (int k = 0; k < numBins; k++)
            {
                float mag = MathF.Exp(proj[off + k]);
                if (mag > 100f) mag = 100f;
                float phase = proj[off + numBins + k];
                specReal[ti * numBins + k] = mag * MathF.Cos(phase);
                specImag[ti * numBins + k] = mag * MathF.Sin(phase);
            }
        }

        var audio = new float[(w.Centered ? t - 1 : t) * w.Hop];
        SpectralKernels.InverseStft(specReal, specImag, t, nFft, w.Hop, skip: w.Centered ? nFft / 2 : (nFft - w.Hop) / 2, audio);
        return audio;
    }
}
