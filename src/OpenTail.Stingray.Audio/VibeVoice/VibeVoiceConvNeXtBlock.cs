using System.Runtime.Intrinsics;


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
    /// <summary>One block on a whole clip, with silence before it.</summary>
    public static float[][] Forward(float[][] channelsMajor, VibeVoiceConvNeXtBlockWeights w, float eps) => Stage(channelsMajor, [w], eps);

    /// <summary>
    /// Blocks one after the other, [channel][time] in and out. Each is <c>x += gamma * depthwise(norm(x))</c>, a convolution over this time and the six before it, and then
    /// <c>x += ffnGamma * narrow(gelu(widen(ffnNorm(x))))</c> (<c>tokenizer_block</c>, and <c>tokenizer_block_streaming</c> with <paramref name="state"/>).
    /// <para>Inside, the values stand time by time, as the two products read them. A thread takes some times through all the steps of a block, so that what lies between them never leaves its
    /// cache; with arrays for the whole recording in between, most of the time went into writing and reading those.</para>
    /// </summary>
    /// <param name="state">What each block heard last, for sound that comes in pieces; null for a clip on its own.</param>
    internal static float[][] Stage(float[][] hidden, VibeVoiceConvNeXtBlockWeights[] blocks, float eps, VibeVoiceTokenizerStreamingState? state = null)
    {
        if (blocks.Length == 0) return hidden;
        int channels = hidden.Length, frames = hidden[0].Length;
        var pool = System.Buffers.ArrayPool<float>.Shared;
        float[] x = pool.Rent(frames * channels), y = pool.Rent(frames * channels);
        InRuns(frames, TurnedAtOnce, (first, count) =>
        {
            for (int c = 0; c < channels; c++)
            {
                var from = hidden[c].AsSpan(first, count);
                for (int t = 0, at = first * channels + c; t < from.Length; t++, at += channels) x[at] = from[t];
            }
        });
        foreach (var block in blocks)
        {
            float[][]? none = null;
            ref float[][]? heard = ref none;
            if (state is not null) heard = ref state.Next();
            heard ??= [new float[(block.Kernel - 1) * channels]];
            Block(x, y, frames, block, eps, heard[0]);
            (x, y) = (y, x);
        }
        var output = new float[channels][];
        for (int c = 0; c < channels; c++) output[c] = GC.AllocateUninitializedArray<float>(frames);
        InRuns(frames, TurnedAtOnce, (first, count) =>
        {
            for (int c = 0; c < channels; c++)
            {
                var to = output[c].AsSpan(first, count);
                for (int t = 0, at = first * channels + c; t < to.Length; t++, at += channels) to[t] = x[at];
            }
        });
        pool.Return(x);
        pool.Return(y);
        return output;
    }

    private const int TurnedAtOnce = 256;
    /// <summary>The most wide values that a thread has between the two products: with their weights they fit its own cache (512 KB).</summary>
    private const int WideAtOnce = 3 << 14;
    /// <summary>Up to this width every thread goes through all the weights for its own times. Beyond it, and for few times, each thread takes some of the weights for all times.</summary>
    internal const int WidestInRuns = 512;

    /// <param name="heard">The last times before this piece after the first norm, [kernel - 1, channels]; replaced by the last of this one.</param>
    private static unsafe void Block(float[] input, float[] output, int frames, VibeVoiceConvNeXtBlockWeights w, float eps, float[] heard)
    {
        int channels = w.NormWeight.Length, wide = w.FfnLinear1Weight.OutDim, before = w.Kernel - 1;
        var pool = System.Buffers.ArrayPool<float>.Shared;
        bool inRuns = channels <= 128 || channels <= WidestInRuns && frames >= 64;
        int most = Math.Max(6, WideAtOnce / wide);
        int run = inRuns ? Math.Clamp((frames + Environment.ProcessorCount - 1) / Environment.ProcessorCount, 6, most) : Math.Max(6, most);
        float[]? all = inRuns ? null : pool.Rent(frames * channels);

        InRuns(frames, run, (first, count) =>
        {
            float[] normed = pool.Rent((before + count) * channels);
            fixed (float* x = input, y = output, n = normed, norm = w.NormWeight, norm2 = w.FfnNormWeight, taps = w.Taps, shift = w.Shift, gamma = w.FfnGamma)
            {
                float* from = x + (long)first * channels, to = y + (long)first * channels;
                int known = Math.Min(before, first);
                if (known < before) heard.AsSpan(known * channels).CopyTo(normed); // only a run at the start of the piece: what the times before it were
                NormTimes(from - (long)known * channels, n + (before - known) * channels, known + count, channels, norm, eps);
                Mix(from, n, to, count, channels, taps, shift, w.Kernel);
                if (all is not null)
                {
                    fixed (float* a = all) NormTimes(to, a + (long)first * channels, count, channels, norm2, eps);
                }
                else
                {
                    float[] widened = pool.Rent(count * wide);
                    var h = widened.AsSpan(0, count * wide);
                    NormTimes(to, n, count, channels, norm2, eps);
                    w.FfnLinear1Weight.ForwardSerial(normed, h, count);
                    Widened(h, w, count);
                    w.FfnLinear2Weight.ForwardSerial(h, normed, count);
                    AddNarrowed(to, n, count, channels, w.FfnLinear2Bias, gamma);
                    pool.Return(widened);
                }
            }
            pool.Return(normed);
        });

        if (all is not null)
        {
            float[] widened = pool.Rent(frames * wide);
            w.FfnLinear1Weight.Forward(all, widened, frames);
            InRuns(frames, run, (first, count) => Widened(widened.AsSpan(first * wide, count * wide), w, count));
            w.FfnLinear2Weight.Forward(widened, all, frames);
            fixed (float* y = output, z = all, gamma = w.FfnGamma) AddNarrowed(y, z, frames, channels, w.FfnLinear2Bias, gamma);
            pool.Return(widened);
            pool.Return(all);
        }

        int kept = Math.Max(0, before - frames); // of what was heard before, when the piece is shorter than the convolution looks back
        heard.AsSpan((before - kept) * channels).CopyTo(heard);
        fixed (float* x = input, h = heard, norm = w.NormWeight)
            NormTimes(x + (long)(frames - (before - kept)) * channels, h + kept * channels, before - kept, channels, norm, eps);
    }

    /// <summary>Runs of times on all threads, or on this one when there is a single run.</summary>
    private static void InRuns(int frames, int run, Action<int, int> body)
    {
        int runs = (frames + run - 1) / run;
        if (runs == 1) body(0, frames);
        else Parallel.For(0, runs, i => body(i * run, Math.Min(run, frames - i * run)));
    }

    /// <summary>Every time divided by the size of its channels, times a weight for each channel.</summary>
    private static unsafe void NormTimes(float* from, float* to, int count, int channels, float* weight, float eps)
    {
        for (; count > 0; count--, from += channels, to += channels)
        {
            var squares = Vector256<float>.Zero;
            int c = 0;
            for (; c + 8 <= channels; c += 8)
            {
                var v = Vector256.Load(from + c);
                squares = Vector256.FusedMultiplyAdd(v, v, squares);
            }
            float sum = Vector256.Sum(squares);
            for (; c < channels; c++) sum += from[c] * from[c];
            float scale = 1f / MathF.Sqrt(sum / channels + eps);
            var scales = Vector256.Create(scale);
            for (c = 0; c + 8 <= channels; c += 8) Vector256.Store(Vector256.Load(from + c) * scales * Vector256.Load(weight + c), to + c);
            for (; c < channels; c++) to[c] = from[c] * scale * weight[c];
        }
    }

    /// <summary><c>y[t] = x[t] + shift + sum taps[k] * normed[t + k]</c>, where <paramref name="normed"/> starts kernel - 1 times earlier.</summary>
    private static unsafe void Mix(float* x, float* normed, float* y, int count, int channels, float* taps, float* shift, int kernel)
    {
        for (; count > 0; count--, x += channels, y += channels, normed += channels)
        {
            int c = 0;
            for (; c + 8 <= channels; c += 8)
            {
                var v = Vector256.Load(x + c) + Vector256.Load(shift + c);
                float* at = normed + c, tap = taps + c;
                for (int k = 0; k < kernel; k++, at += channels, tap += channels) v = Vector256.FusedMultiplyAdd(Vector256.Load(at), Vector256.Load(tap), v);
                v.Store(y + c);
            }
            for (; c < channels; c++)
            {
                float v = x[c] + shift[c];
                for (int k = 0; k < kernel; k++) v += normed[k * channels + c] * taps[k * channels + c];
                y[c] = v;
            }
        }
    }

    private static void Widened(Span<float> h, VibeVoiceConvNeXtBlockWeights w, int count)
    {
        int wide = h.Length / count;
        if (w.FfnLinear1Bias is { } bias)
            for (int t = 0; t < count; t++) System.Numerics.Tensors.TensorPrimitives.Add(h.Slice(t * wide, wide), bias, h.Slice(t * wide, wide));
        Cpu.ErfGelu.InPlace(h);
    }

    private static unsafe void AddNarrowed(float* y, float* z, int count, int channels, float[]? bias, float* gamma)
    {
        fixed (float* b = bias)
        {
            for (; count > 0; count--, y += channels, z += channels)
            {
                int c = 0;
                for (; c + 8 <= channels; c += 8)
                {
                    var v = Vector256.Load(z + c);
                    if (b != null) v += Vector256.Load(b + c);
                    Vector256.FusedMultiplyAdd(v, Vector256.Load(gamma + c), Vector256.Load(y + c)).Store(y + c);
                }
                for (; c < channels; c++) y[c] += (z[c] + (b != null ? b[c] : 0f)) * gamma[c];
            }
        }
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
}

/// <summary>The weights of one <see cref="VibeVoiceConvNeXtBlock"/>. Those of the two products are [out, in], as PyTorch has them.</summary>
public sealed class VibeVoiceConvNeXtBlockWeights
{
    private float[]? _taps, _shift;

    public float[] NormWeight { get; init; } = [];
    public float[][] MixerWeight { get; init; } = []; // [channels][kernel]
    public float[]? MixerBias { get; init; }
    public float[] Gamma { get; init; } = [];
    public float[] FfnNormWeight { get; init; } = [];
    public required Cpu.PackedLinearF32 FfnLinear1Weight { get; init; } // [4*dim, dim]
    public float[]? FfnLinear1Bias { get; init; }
    public required Cpu.PackedLinearF32 FfnLinear2Weight { get; init; } // [dim, 4*dim]
    public float[]? FfnLinear2Bias { get; init; }
    public float[] FfnGamma { get; init; } = [];

    internal int Kernel => MixerWeight[0].Length;
    /// <summary>The convolution's weights times <see cref="Gamma"/>, [kernel, channels].</summary>
    internal float[] Taps => _taps ??= [.. Enumerable.Range(0, Kernel).SelectMany(k => MixerWeight.Select((row, c) => row[k] * Gamma[c]))];
    /// <summary>Its bias times <see cref="Gamma"/>.</summary>
    internal float[] Shift => _shift ??= [.. Gamma.Select((gamma, c) => (MixerBias?[c] ?? 0f) * gamma)];

    /// <param name="matrix">Reads a large matrix in the type it is stored in. Those of the narrow blocks are read as floats: together they take little room, and every thread goes through them.</param>
    internal static VibeVoiceConvNeXtBlockWeights Load(string prefix, int channels, Func<string, float[]> get, Func<string, int, int, Cpu.PackedLinearF32> matrix)
    {
        const int kernel = 7;
        if (channels <= VibeVoiceConvNeXtBlock.WidestInRuns) matrix = (name, outDim, inDim) => new Cpu.PackedLinearF32(get(name), null, outDim, inDim);
        return new()
        {
            NormWeight = get($"{prefix}.norm.weight"),
            MixerWeight = [.. get($"{prefix}.mixer.conv.conv.conv.weight").Chunk(kernel)],
            MixerBias = get($"{prefix}.mixer.conv.conv.conv.bias"),
            Gamma = get($"{prefix}.gamma"),
            FfnNormWeight = get($"{prefix}.ffn_norm.weight"),
            FfnLinear1Weight = matrix($"{prefix}.ffn.linear1.weight", 4 * channels, channels),
            FfnLinear1Bias = get($"{prefix}.ffn.linear1.bias"),
            FfnLinear2Weight = matrix($"{prefix}.ffn.linear2.weight", channels, 4 * channels),
            FfnLinear2Bias = get($"{prefix}.ffn.linear2.bias"),
            FfnGamma = get($"{prefix}.ffn_gamma"),
        };
    }
}
