
namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// Real ConvNeXt-1D causal codec primitives for VibeVoice ASR's speech tokenizer (acoustic +
/// semantic VAE encoders), transcribed directly from
/// `examples/audio.cpp/src/models/vibevoice_asr/speech_tokenizer.cpp`'s `tokenizer_block`/
/// `sconv1d`/`sconv_depthwise1d`/`channel_rms_norm`/`scale_channels` (not guessed) -- despite the
/// generic `mixer_layer` config field name, this is a genuine modern ConvNeXt-1D design (the same
/// family used by newer neural audio codecs), NOT Mamba/SSM. Real causal Conv1d padding: all
/// `(kernel-1)*dilation-(stride-1)` padding goes on the LEFT (causal), plus a real extra RIGHT
/// padding computed to make the output frame count land exactly (the same
/// `ideal_length - length` formula used by Encodec/DAC-family codecs, confirmed via
/// `extra_padding_for_conv1d`). Channels-major layout throughout: `[C][T]` (row per channel).
/// </summary>
public static class VibeVoiceConvNeXtBlock
{
    /// <summary>One real ConvNeXt-1D block: `residual=x; h=ChannelRMSNorm(x) ->
    /// causal DepthwiseConv1d(stride=1) -> per-channel LayerScale(gamma) -> x=residual+h;
    /// residual=x; h=ChannelRMSNorm(x,ffnNorm) -> Linear(dim->4*dim) -> GELU(exact erf) ->
    /// Linear(4*dim->dim) -> per-channel LayerScale(ffnGamma) -> x=residual+h`.</summary>
    public static float[][] Forward(float[][] channelsMajor, VibeVoiceConvNeXtBlockWeights w, float eps)
    {
        int channels = channelsMajor.Length;
        int frames = channelsMajor[0].Length;

        var normed = ChannelRmsNorm(channelsMajor, w.NormWeight, eps);
        var mixed = CausalDepthwiseConv1d(normed, w.MixerWeight, w.MixerBias, kernel: w.MixerWeight[0].Length);
        ScaleChannelsInPlace(mixed, w.Gamma);
        var afterMixer = AddChannelsMajor(channelsMajor, mixed);

        var ffnNormed = ChannelRmsNorm(afterMixer, w.FfnNormWeight, eps);
        var ffnOut = FfnBatched(ffnNormed, w, channels, frames);
        ScaleChannelsInPlace(ffnOut, w.FfnGamma);
        return AddChannelsMajor(afterMixer, ffnOut);
    }

    /// <summary>The pointwise FFN (Linear → GELU(erf) → Linear, weights row-major [out, in]) over all
    /// frames at once: two batched GEMMs through <see cref="Primitives.DenseKernels.LinearBatchedNoBias"/>
    /// instead of one mat-vec per frame, which re-streamed both weight matrices for every frame
    /// (2026-09-25 perf pass). Input and output are channels-major.</summary>
    private static float[][] FfnBatched(float[][] normedChannelsMajor, VibeVoiceConvNeXtBlockWeights w, int channels, int frames)
    {
        int ffnDim = w.FfnLinear1Weight.Length / channels;
        var x = new float[frames * channels];
        Parallel.For(0, channels, c =>
        {
            var src = normedChannelsMajor[c];
            for (int t = 0; t < frames; t++) x[t * channels + c] = src[t];
        });

        var h = new float[frames * ffnDim];
        Primitives.DenseKernels.LinearBatchedNoBias(x, w.FfnLinear1Weight, h, frames, channels, ffnDim);
        Parallel.For(0, frames, t =>
        {
            var row = h.AsSpan(t * ffnDim, ffnDim);
            if (w.FfnLinear1Bias is { } b1) System.Numerics.Tensors.TensorPrimitives.Add(row, b1, row);
            for (int c = 0; c < ffnDim; c++) row[c] = GeluErf(row[c]);
        });

        var y = new float[frames * channels];
        Primitives.DenseKernels.LinearBatchedNoBias(h, w.FfnLinear2Weight, y, frames, ffnDim, channels);
        var output = new float[channels][];
        Parallel.For(0, channels, c =>
        {
            var row = new float[frames];
            float b = w.FfnLinear2Bias?[c] ?? 0f;
            for (int t = 0; t < frames; t++) row[t] = y[t * channels + c] + b;
            output[c] = row;
        });
        return output;
    }

    /// <summary>Real STREAMING ConvNeXt-1D block, ported from `tokenizer_block_streaming` (not
    /// guessed): identical to <see cref="Forward"/> except the depthwise mixer conv uses
    /// <see cref="SConvDepthwise1dStreaming"/> (real per-call cache) instead of the whole-clip
    /// causal zero-padded version -- the FFN half has no conv, so it's unchanged.</summary>
    public static float[][] ForwardStreaming(float[][] channelsMajor, VibeVoiceConvNeXtBlockWeights w, float eps, ref float[][]? cache)
    {
        int channels = channelsMajor.Length;
        int frames = channelsMajor[0].Length;

        var normed = ChannelRmsNorm(channelsMajor, w.NormWeight, eps);
        var mixed = SConvDepthwise1dStreaming(normed, w.MixerWeight, w.MixerBias, stride: 1, ref cache);
        ScaleChannelsInPlace(mixed, w.Gamma);
        var afterMixer = AddChannelsMajor(channelsMajor, mixed);

        var ffnNormed = ChannelRmsNorm(afterMixer, w.FfnNormWeight, eps);
        var ffnOut = FfnBatched(ffnNormed, w, channels, frames);
        ScaleChannelsInPlace(ffnOut, w.FfnGamma);
        return AddChannelsMajor(afterMixer, ffnOut);
    }

    /// <summary>Real causal Conv1d (full, not depthwise): weight `[outCh][inCh][kernel]`, causal
    /// left-pad `(kernel-1)*dilation-(stride-1)` plus the real Encodec/DAC-style extra right pad to
    /// land the output frame count exactly, matching `sconv1d`.</summary>
    public static (float[][] Output, int OutFrames) CausalConv1d(float[][] channelsMajorIn, float[][][] weight, float[]? bias, int stride, int dilation = 1)
    {
        int inCh = channelsMajorIn.Length;
        int frames = channelsMajorIn[0].Length;
        int outCh = weight.Length;
        int kernel = weight[0][0].Length;
        int padTotal = (kernel - 1) * dilation - (stride - 1);
        int extra = ExtraPaddingForConv1d(frames, kernel, stride, padTotal);
        var padded = PadFrames(channelsMajorIn, padTotal, extra);
        int paddedFrames = padded[0].Length;
        int outFrames = (paddedFrames - (kernel - 1) * dilation - 1) / stride + 1;

        var output = Primitives.PackedConvKernels.Conv1d(padded, weight, bias, stride, dilation, outFrames);
        return (output, outFrames);
    }

    /// <summary>Real causal DepthwiseConv1d (stride=1 only, as used inside every ConvNeXt block):
    /// weight `[channels][kernel]`, same causal+extra padding convention as
    /// <see cref="CausalConv1d"/>.</summary>
    public static float[][] CausalDepthwiseConv1d(float[][] channelsMajor, float[][] weight, float[]? bias, int kernel, int dilation = 1)
    {
        int channels = channelsMajor.Length;
        int frames = channelsMajor[0].Length;
        int padTotal = (kernel - 1) * dilation; // stride=1 -> (stride-1)=0
        int extra = ExtraPaddingForConv1d(frames, kernel, 1, padTotal);
        var padded = PadFrames(channelsMajor, padTotal, extra);
        int paddedFrames = padded[0].Length;
        int outFrames = paddedFrames - (kernel - 1) * dilation;

        return Depthwise(padded, weight, bias, stride: 1, dilation, outFrames);
    }

    /// <summary>
    /// Real STREAMING full Conv1d, ported from `tokenizer_audio.cpp`'s `sconv1d_streaming` (not
    /// guessed): unlike <see cref="CausalConv1d"/>'s zero-padding, the causal left-context comes
    /// from a real per-call CACHE (the previous call's own trailing input frames), concatenated
    /// before a plain unpadded (`padding=0`) convolution -- no `ExtraPaddingForConv1d` trick
    /// needed since the cache supplies exact context. `cache` is `null` on the very first call
    /// (real reference: `VibeVoiceTokenizerStreamingState`'s caches lazily zero-initialize on
    /// first use) and is updated in place to the new real cache (the trailing
    /// `contextFrames = (kernel-1)*dilation-(stride-1)` frames of `concat(cache, input)`) for the
    /// next call.</summary>
    public static float[][] SConv1dStreaming(float[][] channelsMajorIn, float[][][] weight, float[]? bias, int stride, ref float[][]? cache, int dilation = 1)
    {
        int inCh = channelsMajorIn.Length;
        int outCh = weight.Length;
        int kernel = weight[0][0].Length;
        int contextFrames = (kernel - 1) * dilation - (stride - 1);
        var full = ConcatFrames(cache ??= ZeroCache(inCh, contextFrames), channelsMajorIn);
        int fullLen = full[0].Length;
        int outFrames = (fullLen - (kernel - 1) * dilation - 1) / stride + 1;

        var output = Primitives.PackedConvKernels.Conv1d(full, weight, bias, stride, dilation, outFrames);
        cache = LastFrames(full, contextFrames);
        return output;
    }

    /// <summary>Real STREAMING DepthwiseConv1d, ported from `sconv_depthwise1d_streaming` (not
    /// guessed) -- same cache convention as <see cref="SConv1dStreaming"/>.</summary>
    public static float[][] SConvDepthwise1dStreaming(float[][] channelsMajor, float[][] weight, float[]? bias, int stride, ref float[][]? cache, int dilation = 1)
    {
        int channels = channelsMajor.Length;
        int kernel = weight[0].Length;
        int contextFrames = (kernel - 1) * dilation - (stride - 1);
        var full = ConcatFrames(cache ??= ZeroCache(channels, contextFrames), channelsMajor);
        int fullLen = full[0].Length;
        int outFrames = (fullLen - (kernel - 1) * dilation - 1) / stride + 1;

        var output = Depthwise(full, weight, bias, stride, dilation, outFrames);
        cache = LastFrames(full, contextFrames);
        return output;
    }

    /// <summary>Real STREAMING `ConvTranspose1d`, ported from `sconv_transpose1d_streaming` (not
    /// guessed): the previous chunk's real trailing INPUT frames (not output) are prepended before
    /// running the SAME real unpadded transpose-conv + all-from-the-right trim
    /// (`kTokenizerConvTransposeTrimRightRatio=1.0`, matching the non-streaming
    /// `CausalConvTranspose1d`'s real crop convention) that the whole-clip decoder uses, then only
    /// the LAST `inputFrames*stride` samples of the trimmed result are kept (discarding the
    /// portion influenced by the cache's own extra context) -- this is what makes chunk boundaries
    /// causally consistent with a whole-clip decode. `cache` is updated to the trailing
    /// `kernel-1` frames of `concat(cache, input)` (the raw INPUT, matching the regular streaming
    /// convs' cache convention, not the output).</summary>
    public static float[][] SConvTranspose1dStreaming(float[][] input, float[][][] weight, float[] bias, int stride, ref float[][]? cache)
    {
        int inChannels = input.Length;
        int inFrames = input[0].Length;
        int outChannels = weight[0].Length;
        int kernel = weight[0][0].Length;
        int contextFrames = kernel - 1;

        var full = ConcatFrames(cache ??= ZeroCache(inChannels, contextFrames), input);
        if (kernel < stride) throw new InvalidOperationException("VibeVoice streaming tokenizer ConvTranspose1d padding_total is negative.");
        // Real kTokenizerConvTransposeTrimRightRatio=1.0: the right edge loses kernel-stride, and of the rest only the new frames' samples are kept.
        var output = Primitives.PackedConvKernels.ConvTranspose1d(full, weight, bias, stride, firstFrame: full[0].Length - inFrames);
        cache = LastFrames(full, contextFrames);
        return output;
    }

    /// <summary><c>out[c][t] = bias[c] + sum weight[c][k] * input[c][t*stride + k*dilation]</c>, a tap over the whole row at a time.</summary>
    private static float[][] Depthwise(float[][] input, float[][] weight, float[]? bias, int stride, int dilation, int outFrames)
    {
        var output = new float[input.Length][];
        Parallel.For(0, input.Length, c =>
        {
            var row = new float[outFrames];
            row.AsSpan().Fill(bias?[c] ?? 0f);
            var wRow = weight[c];
            var srcRow = input[c];
            for (int k = 0; k < wRow.Length; k++)
            {
                if (stride == 1) System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(srcRow.AsSpan(k * dilation, outFrames), wRow[k], row, row);
                else for (int t = 0; t < outFrames; t++) row[t] += wRow[k] * srcRow[t * stride + k * dilation];
            }
            output[c] = row;
        });
        return output;
    }

    private static float[][] ZeroCache(int channels, int frames)
    {
        var cache = new float[channels][];
        for (int c = 0; c < channels; c++) cache[c] = new float[frames];
        return cache;
    }

    private static float[][] ConcatFrames(float[][] a, float[][] b)
    {
        int channels = a.Length;
        var output = new float[channels][];
        for (int c = 0; c < channels; c++)
        {
            var row = new float[a[c].Length + b[c].Length];
            Array.Copy(a[c], 0, row, 0, a[c].Length);
            Array.Copy(b[c], 0, row, a[c].Length, b[c].Length);
            output[c] = row;
        }
        return output;
    }

    private static float[][] LastFrames(float[][] channelsMajor, int frames)
    {
        int channels = channelsMajor.Length;
        var output = new float[channels][];
        for (int c = 0; c < channels; c++)
        {
            var row = new float[frames];
            Array.Copy(channelsMajor[c], channelsMajor[c].Length - frames, row, 0, frames);
            output[c] = row;
        }
        return output;
    }

    /// <summary>Real Encodec/DAC-family extra right-padding formula, matching
    /// `extra_padding_for_conv1d` exactly.</summary>
    public static int ExtraPaddingForConv1d(int length, int kernel, int stride, int padTotal)
    {
        double nFrames = ((double)(length - kernel + padTotal) / stride) + 1.0;
        int ceilFrames = (int)Math.Ceiling(nFrames);
        int idealLength = (ceilFrames - 1) * stride + (kernel - padTotal);
        return idealLength - length;
    }

    private static float[][] PadFrames(float[][] channelsMajor, int left, int right)
    {
        int channels = channelsMajor.Length;
        int frames = channelsMajor[0].Length;
        var output = new float[channels][];
        for (int c = 0; c < channels; c++)
        {
            var row = new float[left + frames + right];
            Array.Copy(channelsMajor[c], 0, row, left, frames);
            output[c] = row;
        }
        return output;
    }

    /// <summary>Real channel RMSNorm: normalizes across the CHANNEL axis per frame (not per
    /// channel across time), affine weight only (no bias), matching `channel_rms_norm`'s
    /// transpose-to-[B,T,C]-then-RMSNorm-then-transpose-back convention.</summary>
    internal static float[][] ChannelRmsNorm(float[][] channelsMajor, float[] weight, float eps)
    {
        int channels = channelsMajor.Length;
        int frames = channelsMajor[0].Length;
        var output = new float[channels][];
        for (int c = 0; c < channels; c++) output[c] = new float[frames];

        // A block of times at once, channel by channel: the same sums in the same order as one time at a go, without hopping between rows.
        const int block = 1024;
        Parallel.For(0, (frames + block - 1) / block, b =>
        {
            int t0 = b * block, n = Math.Min(block, frames - t0);
            Span<double> sumSq = stackalloc double[block];
            Span<float> invRms = stackalloc float[block];
            sumSq[..n].Clear();
            for (int c = 0; c < channels; c++)
            {
                var row = channelsMajor[c].AsSpan(t0, n);
                for (int t = 0; t < row.Length; t++) sumSq[t] += (double)row[t] * row[t];
            }
            for (int t = 0; t < n; t++) invRms[t] = (float)(1.0 / Math.Sqrt(sumSq[t] / channels + eps));
            for (int c = 0; c < channels; c++)
            {
                var dst = output[c].AsSpan(t0, n);
                System.Numerics.Tensors.TensorPrimitives.Multiply(channelsMajor[c].AsSpan(t0, n), invRms[..n], dst);
                System.Numerics.Tensors.TensorPrimitives.Multiply(dst, weight[c], dst);
            }
        });
        return output;
    }

    private static void ScaleChannelsInPlace(float[][] channelsMajor, float[] gamma)
    {
        for (int c = 0; c < channelsMajor.Length; c++)
            System.Numerics.Tensors.TensorPrimitives.Multiply(channelsMajor[c], gamma[c], channelsMajor[c]);
    }

    private static float[][] AddChannelsMajor(float[][] a, float[][] b)
    {
        var output = new float[a.Length][];
        for (int c = 0; c < a.Length; c++)
        {
            var row = new float[a[c].Length];
            System.Numerics.Tensors.TensorPrimitives.Add(a[c], b[c].AsSpan(0, row.Length), row);
            output[c] = row;
        }
        return output;
    }

    private static float[][] Transpose(float[][] input, int dim0, int dim1)
    {
        var output = new float[dim1][];
        for (int j = 0; j < dim1; j++) output[j] = new float[dim0];
        for (int i = 0; i < dim0; i++)
            for (int j = 0; j < dim1; j++)
                output[j][i] = input[i][j];
        return output;
    }

    private static float[] LinearRow(float[] input, float[] weight, float[]? bias, int inDim, int outDim)
    {
        var output = new float[outDim];
        var inputSpan = input.AsSpan(0, inDim);
        for (int o = 0; o < outDim; o++)
        {
            float b = bias?[o] ?? 0f;
            output[o] = b + System.Numerics.Tensors.TensorPrimitives.Dot(inputSpan, weight.AsSpan(o * inDim, inDim));
        }
        return output;
    }

    private static float GeluErf(float x) => 0.5f * x * (1f + Erf(x * 0.70710678f));

    private static float Erf(float x)
    {
        float sign = x < 0 ? -1f : 1f;
        x = MathF.Abs(x);
        const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f, a4 = -1.453152027f, a5 = 1.061405429f, p = 0.3275911f;
        float t = 1f / (1f + p * x);
        float y = 1f - ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * MathF.Exp(-x * x);
        return sign * y;
    }
}

/// <summary>Weights for one <see cref="VibeVoiceConvNeXtBlock"/>. Depthwise mixer weight is
/// `[channels][kernel]` (flattened from the real PyTorch `[channels,1,kernel]` layout); FFN linear
/// weights are real PyTorch `[out,in]` row-major.</summary>
public sealed class VibeVoiceConvNeXtBlockWeights
{
    public float[] NormWeight { get; set; } = [];
    public float[][] MixerWeight { get; set; } = []; // [channels][kernel]
    public float[]? MixerBias { get; set; }
    public float[] Gamma { get; set; } = [];
    public float[] FfnNormWeight { get; set; } = [];
    public float[] FfnLinear1Weight { get; set; } = []; // [4*dim, dim]
    public float[]? FfnLinear1Bias { get; set; }
    public float[] FfnLinear2Weight { get; set; } = []; // [dim, 4*dim]
    public float[]? FfnLinear2Bias { get; set; }
    public float[] FfnGamma { get; set; } = [];
}
