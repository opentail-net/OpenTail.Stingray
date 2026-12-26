using OpenTail.Stingray.Cpu;
using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.HiggsAudio;

/// <summary>
/// Real forward pass for Higgs Audio TTS's acoustic codec DECODE path, ported from `codec.cpp`'s
/// `quantizer_decode`/`acoustic_decoder` (not guessed): sum of 8 real RVQ-level embedding
/// lookups projected into a shared 1024-dim space, then a standard (NON-causal, symmetric-
/// padding) DAC-lineage decoder -- `Linear(1024-&gt;256) -&gt; Conv1d(256-&gt;1024,k=7) -&gt; 5x
/// [Snake -&gt; ConvTranspose1d(ratio) -&gt; 3x ResidualUnit(dilations 1/3/9)] -&gt; Snake -&gt;
/// Conv1d(32-&gt;1,k=7)`. Genuinely different convolution convention from every DAC-lineage
/// decoder ported elsewhere this session (OmniVoice/MOSS-TTS-Nano/VoxCPM2 are all CAUSAL,
/// left-only padding) -- this one uses real symmetric padding and PyTorch's standard
/// `ConvTranspose1d(padding, output_padding)` semantics directly (confirmed via
/// `conv_transpose_with_adjusted_output_padding`'s real crop-length formula, reduced here to the
/// mathematically equivalent direct index mapping rather than the reference's
/// build-full-then-crop approach).
/// </summary>
public static class HiggsCodecDecoder
{
    private const int SamplesPerFrame = 960, TailFrames = 8, WholeFrames = 512, WindowFrames = 128, ContextFrames = 32;

    /// <summary>
    /// The sound of a whole piece of speech. The decoder looks ahead, so the last frame is repeated after the end and cut off again; without that the end hisses. More than 20 s are decoded
    /// in windows that overlap, which needs less memory. Both as in the reference.
    /// </summary>
    public static float[] DecodeWhole(HiggsCodecDecoderWeights w, int[][] codes)
    {
        int[][] all = [.. codes, .. Enumerable.Repeat(codes[^1], TailFrames)];
        int window = all.Length <= WholeFrames ? all.Length : WindowFrames;
        var sound = new float[codes.Length * SamplesPerFrame];
        for (int at = 0; at < codes.Length; at += window)
        {
            int from = Math.Max(0, at - ContextFrames), to = Math.Min(all.Length, at + window + ContextFrames);
            float[] part = Decode(w, all[from..to]);
            Array.Copy(part, (at - from) * SamplesPerFrame, sound, at * SamplesPerFrame, Math.Min(window, codes.Length - at) * SamplesPerFrame);
        }
        return sound;
    }

    /// <summary>Decodes `codes[frames][8]` (RVQ code ids per frame, each codebook a value in
    /// `[0, 1024)`) into a mono 24kHz waveform.</summary>
    public static float[] Decode(HiggsCodecDecoderWeights w, int[][] codes)
    {
        int frames = codes.Length;
        var quantized = QuantizerDecode(w, codes); // [frames][1024]

        // fc2: Linear(1024 -> 256) per frame, then transpose to channel-major [256, frames].
        var hidden = new float[HiggsCodecDecoderWeights.AcousticHiddenSize * frames];
        for (int t = 0; t < frames; t++)
        {
            var projected = Linear(quantized[t], w.AcousticProjectWeight, w.AcousticProjectBias,
                HiggsCodecDecoderWeights.CodecHiddenSize, HiggsCodecDecoderWeights.AcousticHiddenSize);
            for (int c = 0; c < HiggsCodecDecoderWeights.AcousticHiddenSize; c++) hidden[c * frames + t] = projected[c];
        }

        int length = frames;
        hidden = HifiGanKernels.Conv1dPadded(hidden, HiggsCodecDecoderWeights.AcousticHiddenSize, length,
            w.DecoderInputConvWeight, w.DecoderInputConvBias, HiggsCodecDecoderWeights.DecoderChannels[0], kernel: 7, dilation: 1, pad: 3);

        for (int block = 0; block < HiggsCodecDecoderWeights.UpsampleRatios.Length; block++)
        {
            int inChannels = HiggsCodecDecoderWeights.DecoderChannels[block];
            int outChannels = HiggsCodecDecoderWeights.DecoderChannels[block + 1];
            int ratio = HiggsCodecDecoderWeights.UpsampleRatios[block];
            var bw = w.DecoderBlocks[block];

            Snake(hidden, hidden, bw.SnakeAlpha, inChannels, length);
            int padding = (ratio + 1) / 2;
            int outputPadding = ratio % 2;
            hidden = HifiGanKernels.ConvTranspose1dCropped(hidden, inChannels, length, bw.ConvTransposeWeight, bw.ConvTransposeBias,
                outChannels, kernel: 2 * ratio, stride: ratio, padding: padding, outputPadding: outputPadding);
            length = hidden.Length / outChannels;

            for (int unit = 0; unit < 3; unit++)
                ResidualUnit(hidden, outChannels, length, bw.ResidualUnits[unit], HiggsCodecDecoderWeights.ResidualDilations[unit]);
        }

        int last = HiggsCodecDecoderWeights.DecoderChannels[^1];
        Snake(hidden, hidden, w.DecoderOutputSnakeAlpha, last, length);
        return HifiGanKernels.Conv1dPadded(hidden, last, length, w.DecoderOutputConvWeight, w.DecoderOutputConvBias, 1, kernel: 7, dilation: 1, pad: 3);
    }

    private static float[][] QuantizerDecode(HiggsCodecDecoderWeights w, int[][] codes)
    {
        int frames = codes.Length;
        var sum = new float[frames][];
        for (int t = 0; t < frames; t++) sum[t] = new float[HiggsCodecDecoderWeights.CodecHiddenSize];

        int codebookDim = HiggsCodecDecoderWeights.CodebookDim;
        int codecHidden = HiggsCodecDecoderWeights.CodecHiddenSize;

        for (int cb = 0; cb < HiggsCodecDecoderWeights.NumCodebooks; cb++)
        {
            var q = w.Quantizers[cb];
            Parallel.For(0, frames, t =>
            {
                int id = codes[t][cb];
                var embed = q.CodebookEmbed.AsSpan(id * codebookDim, codebookDim);
                var sumT = sum[t];
                for (int o = 0; o < codecHidden; o++)
                {
                    float proj = q.ProjectOutBias[o] + TensorPrimitives.Dot(q.ProjectOutWeight.AsSpan(o * codebookDim, codebookDim), embed);
                    sumT[o] += proj;
                }
            });
        }
        return sum;
    }

    private static void ResidualUnit(float[] x, int channels, int length, HiggsCodecResidualUnitWeights w, int dilation)
    {
        var h = new float[x.Length];
        Snake(x, h, w.Snake1Alpha, channels, length);
        h = HifiGanKernels.Conv1dPadded(h, channels, length, w.Conv1Weight, w.Conv1Bias, channels, kernel: 7, dilation, pad: 3 * dilation);
        Snake(h, h, w.Snake2Alpha, channels, length);
        h = HifiGanKernels.Conv1dPadded(h, channels, length, w.Conv2Weight, w.Conv2Bias, channels, kernel: 1, dilation: 1, pad: 0);
        TensorPrimitives.Add((ReadOnlySpan<float>)x, h, x);
    }

    /// <summary>Real Snake activation: `x + sin(alpha*x)^2/(alpha+1e-9)`, per-channel alpha, over rows [channels, length].</summary>
    private static void Snake(float[] x, float[] output, float[] alpha, int channels, int length) =>
        SnakeKernels.Channels(x, output, alpha, channels, length);

    private static float[] Linear(float[] input, float[] weight, float[] bias, int inDim, int outDim) =>
        DenseKernels.Linear(input, weight, bias, inDim, outDim);
}
