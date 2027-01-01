
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Shared low-level conv primitives for the HiFi-GAN family of vocoders (Piper, MeloTTS): dilated
/// "same"-padded Conv1d, ConvTranspose1d (weight_norm-exported [inCh,outCh,kernel] layout), and
/// LeakyReLU. Extracted from the original Piper-only implementation so MeloTTS's `Generator`
/// (a different, more elaborate `ResBlock1`-based topology -- 3 conv pairs per resblock at fixed
/// dilations [1,3,5], vs. whatever simpler resblock shape Piper's checkpoint used) doesn't
/// hand-roll a second copy of the underlying conv math, even though the resblock LOOP STRUCTURE
/// itself differs enough between the two checkpoints that it isn't shared (see
/// <see cref="OpenTail.Stingray.Audio.Piper.PiperHifiGanDecoder"/> vs `MeloGenerator`).
/// </summary>
public static class HifiGanKernels
{
    public static float LeakyRelu(float v, float alpha = 0.1f) => v >= 0f ? v : v * alpha;

    public static void ReluInPlace(float[] x) => TensorPrimitives.Max((ReadOnlySpan<float>)x, 0f, x);

    public static void LeakyReluInPlace(Span<float> x, float alpha = 0.1f)
    {
        int i = 0;
        if (Avx.IsSupported && x.Length >= 8)
        {
            var vZero = Vector256<float>.Zero;
            var vAlpha = Vector256.Create(alpha);
            unsafe
            {
                fixed (float* p = x)
                {
                    for (; i + 8 <= x.Length; i += 8)
                    {
                        var v = Avx.LoadVector256(p + i);
                        var vNeg = Avx.Multiply(v, vAlpha);
                        var mask = Avx.Compare(v, vZero, FloatComparisonMode.OrderedGreaterThanOrEqualNonSignaling);
                        var res = Avx.BlendVariable(vNeg, v, mask);
                        Avx.Store(p + i, res);
                    }
                }
            }
        }
        for (; i < x.Length; i++)
        {
            if (x[i] < 0f) x[i] *= alpha;
        }
    }

    /// <summary>Real `torch.nn.functional.interpolate(x, scale_factor=[s], mode="linear")` (default
    /// `align_corners=False`), channel-first `[ch,tIn]` -&gt; `[ch,tOut]` where `tOut = floor(tIn*scale)`.
    /// Per-output-sample source coordinate: `src = (o+0.5)*(tIn/tOut) - 0.5`, clamped to `&gt;=0`, linearly
    /// interpolated between `floor(src)` and `min(floor(src)+1, tIn-1)`. Verified bit-exact (max abs diff
    /// 0.0) against real PyTorch in `scratch-llamacpp-ref/xtts_interpolate_golden.py` -- used by XTTS-v2's
    /// `HifiDecoder.forward` to upsample GPT latents before the vocoder.</summary>
    public static float[] LinearInterpolate1d(float[] input, int ch, int tIn, double scale, out int tOut)
    {
        tOut = (int)Math.Floor(tIn * scale);
        double realScale = (double)tIn / tOut;
        var output = new float[ch * tOut];
        for (int c = 0; c < ch; c++)
        {
            int srcBase = c * tIn;
            int dstBase = c * tOut;
            for (int o = 0; o < tOut; o++)
            {
                double src = (o + 0.5) * realScale - 0.5;
                if (src < 0.0) src = 0.0;
                int i0 = (int)Math.Floor(src);
                int i1 = Math.Min(i0 + 1, tIn - 1);
                double frac = src - i0;
                output[dstBase + o] = (float)(input[srcBase + i0] * (1.0 - frac) + input[srcBase + i1] * frac);
            }
        }
        return output;
    }

    public static float[] Conv1dSamePad(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel) =>
        Conv1dDilated(input, inCh, t, weight, bias, outCh, kernel, dilation: 1);

    public static float[] Conv1dDilated(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int dilation)
    {
        var output = new float[outCh * t];
        Conv1dDilated(input, inCh, t, weight, bias, outCh, kernel, dilation, output);
        return output;
    }

    public static void Conv1dDilated(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int dilation, float[] output) =>
        Conv1dPadded(input, inCh, t, weight, bias, outCh, kernel, dilation, (kernel * dilation - dilation) / 2, output);

    /// <summary>
    /// Stride-1 Conv1d with the output as long as the input and zeros beyond both ends: <paramref name="pad"/> is how far before its own time
    /// the first tap reads. <c>(kernel-1)*dilation</c> is a causal convolution, 0 a look-ahead one, half of it "same" padding.
    /// Layout: input [inCh, t], weight [outCh, inCh, kernel], output [outCh, t].
    /// </summary>
    public static float[] Conv1dPadded(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int dilation, int pad)
    {
        var output = new float[outCh * t];
        Conv1dPadded(input, inCh, t, weight, bias, outCh, kernel, dilation, pad, output);
        return output;
    }

    /// <summary>As the allocating overload, into the first <c>outCh * t</c> floats of <paramref name="output"/>.</summary>
    public static void Conv1dPadded(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int dilation, int pad, float[] output)
    {
        if (PackedSgemmF32.IsSupported && t >= 64 && inCh * kernel >= 16)
        {
            Conv1dGemm(input, inCh, t, weight, bias, outCh, kernel, 1, dilation, pad, t, output);
            return;
        }
        Parallel.For(0, outCh, oc =>
        {
            float b = bias is null ? 0f : bias[oc];
            int wBase = oc * inCh * kernel;
            output.AsSpan(oc * t, t).Fill(b);

            for (int ic = 0; ic < inCh; ic++)
            {
                int wcBase = wBase + ic * kernel;
                int srcBase = ic * t;
                int dstBase = oc * t;
                for (int k = 0; k < kernel; k++)
                {
                    float weightVal = weight[wcBase + k];
                    int shift = k * dilation - pad;
                    AxpyShifted(output, dstBase, input, srcBase, t, weightVal, shift);
                }
            }
        });
    }

    /// <summary>
    /// Conv1d that moves <paramref name="stride"/> input times for each of its <paramref name="outT"/> output times, with zeros beyond both ends; <paramref name="pad"/> is how far before
    /// the input the first tap of the first output reads. Layout: input [inCh, t], weight [outCh, inCh, kernel], output [outCh, outT].
    /// </summary>
    public static float[] Conv1dStrided(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int stride, int dilation, int pad, int outT)
    {
        var output = new float[outCh * outT];
        if (PackedSgemmF32.IsSupported)
        {
            Conv1dGemm(input, inCh, t, weight, bias, outCh, kernel, stride, dilation, pad, outT, output);
            return output;
        }
        Parallel.For(0, outCh, oc =>
        {
            for (int ti = 0; ti < outT; ti++)
            {
                float sum = bias is null ? 0f : bias[oc];
                for (int k = 0; k < kernel; k++)
                {
                    int from = ti * stride + k * dilation - pad;
                    if ((uint)from >= (uint)t) continue;
                    for (int ic = 0; ic < inCh; ic++) sum += weight[(oc * inCh + ic) * kernel + k] * input[ic * t + from];
                }
                output[oc * outT + ti] = sum;
            }
        });
        return output;
    }

    /// <summary>
    /// The same convolution as a matrix product, a few output times at a go. The loop above streams a whole row through memory for every single
    /// weight, which gets slow once a row outgrows the cache (about 2 s of sound in a vocoder's last stage). Here each block gathers its inputs as
    /// <c>[time, tap, channel]</c>, so a tap is one copy, and everything it touches stays in the cache. The weights are repacked on every call:
    /// that is cheap beside the product of a long sound, and keeping a packed copy as well would double the memory of the model. A layer with many channels and few times keeps
    /// only the packed copy instead, in a <see cref="PackedConv1d"/>.
    /// </summary>
    private static unsafe void Conv1dGemm(float[] input, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int stride, int dilation, int pad, int outT, float[] output)
    {
        const int nr = PackedSgemmF32.Nr;
        int patch = inCh * kernel;
        // The kernel reads the weights with aligned loads, which an array does not promise.
        nint packed = (nint)NativeMemory.AlignedAlloc((nuint)(PackedSgemmF32.PackedFloats(outCh, patch) * sizeof(float)), 64);
        try
        {
            Parallel.For(0, (outCh + nr - 1) / nr, p =>
            {
                var panel = new Span<float>((float*)packed + (long)p * patch * nr, patch * nr);
                int valid = Math.Min(nr, outCh - p * nr);
                if (valid < nr) panel.Clear();
                for (int j = 0; j < valid; j++)
                    for (int ic = 0; ic < inCh; ic++)
                    {
                        var taps = weight.AsSpan(((p * nr + j) * inCh + ic) * kernel, kernel);
                        for (int k = 0; k < kernel; k++) panel[(k * inCh + ic) * nr + j] = taps[k];
                    }
            });
            Conv1dInBlocks(input, inCh, t, outCh, kernel, stride, dilation, pad, outT, output, (patches, y, m) =>
            {
                fixed (float* pY = y, pX = patches, pB = bias) PackedSgemmF32.GemmSerial(pY, pX, (float*)packed, pB, m, outCh, patch);
            });
        }
        finally { NativeMemory.AlignedFree((void*)packed); }
    }

    /// <summary>
    /// A convolution in blocks of 48 output times, side by side: <paramref name="product"/> gets the inputs of a block as [time, tap, channel], where its outputs go as [time, channel], and
    /// how many times there are.
    /// </summary>
    internal static void Conv1dInBlocks(float[] input, int inCh, int t, int outCh, int kernel, int stride, int dilation, int pad, int outT, float[] output, Action<float[], float[], int> product)
    {
        const int rows = 48;
        int patch = inCh * kernel;
        var pool = System.Buffers.ArrayPool<float>.Shared;
        float[] byTime = pool.Rent(inCh * t);
        Parallel.For(0, (t + rows - 1) / rows, b =>
        {
            int t0 = b * rows, t1 = Math.Min(t, t0 + rows);
            for (int ic = 0; ic < inCh; ic++)
                for (int ti = t0, src = ic * t; ti < t1; ti++) byTime[ti * inCh + ic] = input[src + ti];
        });
        Parallel.For(0, (outT + rows - 1) / rows, b =>
        {
            int t0 = b * rows, m = Math.Min(outT, t0 + rows) - t0;
            float[] patches = pool.Rent(m * patch), y = pool.Rent(m * outCh);
            for (int r = 0; r < m; r++)
                for (int k = 0; k < kernel; k++)
                {
                    int from = (t0 + r) * stride + k * dilation - pad;
                    var tap = patches.AsSpan(r * patch + k * inCh, inCh);
                    if ((uint)from < (uint)t) byTime.AsSpan(from * inCh, inCh).CopyTo(tap);
                    else tap.Clear();
                }
            product(patches, y, m);
            for (int oc = 0; oc < outCh; oc++)
                for (int r = 0, dst = oc * outT + t0; r < m; r++) output[dst + r] = y[r * outCh + oc];
            pool.Return(patches);
            pool.Return(y);
        });
        pool.Return(byTime);
    }

    /// <summary>output[dstBase+ti] += weight * input[srcBase+ti+shift] for all ti where the shifted
    /// index is in-range, vectorized over the valid contiguous span.</summary>
    private static void AxpyShifted(float[] output, int dstBase, float[] input, int srcBase, int t, float weight, int shift)
    {
        int tiStart = Math.Max(0, -shift);
        int tiEnd = Math.Min(t, t - shift);
        if (tiStart >= tiEnd) return;
        int len = tiEnd - tiStart;
        var src = new ReadOnlySpan<float>(input, srcBase + tiStart + shift, len);
        var dst = new Span<float>(output, dstBase + tiStart, len);
        TensorPrimitives.MultiplyAdd(src, weight, dst, dst);
    }

    /// <summary>Snake activation in place, <c>x + sin(alpha*x)^2 / alpha</c>, with one alpha per channel of [ch, t].</summary>
    public static void SnakeInPlace(float[] x, float[] alpha, int ch, int t) => SnakeKernels.Channels(x, x, alpha, ch, t);

    /// <summary>
    /// PyTorch ConvTranspose1d with padding and output padding: <c>outT = (t-1)*stride - 2*padding + kernel + outputPadding</c>.
    /// Input [inCh, t], weight [inCh, outCh, kernel], output [outCh, outT].
    /// </summary>
    public static float[] ConvTranspose1dCropped(float[] x, int inCh, int t, float[] weight, float[] bias, int outCh, int kernel, int stride, int padding, int outputPadding = 0) =>
        ConvTranspose1dWindow(x, inCh, t, weight, bias, outCh, kernel, stride, padding, (t - 1) * stride - 2 * padding + kernel + outputPadding);

    /// <summary>weight shape [inCh, outCh, kernel] (ConvTranspose convention). pad = (kernel-stride)/2
    /// (matches HiFi-GAN's ONNX-exported explicit pads, symmetric for every checkpoint seen so far).</summary>
    public static float[] ConvTranspose1d(float[] input, int inCh, int t, float[] weight, float[] bias, int outCh, int kernel, int stride) =>
        ConvTranspose1dWindow(input, inCh, t, weight, bias, outCh, kernel, stride, (kernel - stride) / 2, t * stride);

    /// <summary>
    /// ConvTranspose1d, keeping <paramref name="outT"/> samples from <paramref name="skip"/> on; <paramref name="skip"/> 0 and
    /// <c>outT = t*stride</c> is the causal form. Input [inCh, t], weight [inCh, outCh, kernel], output [outCh, outT].
    /// </summary>
    public static float[] ConvTranspose1dWindow(float[] x, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int stride, int skip, int outT)
    {
        var output = new float[outCh * outT];
        ConvTranspose1dWindow(x, inCh, t, weight, bias, outCh, kernel, stride, skip, outT, output);
        return output;
    }

    /// <summary>As the allocating overload, into the first <c>outCh * outT</c> floats of <paramref name="output"/>.</summary>
    public static void ConvTranspose1dWindow(float[] x, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int stride, int skip, int outT, float[] output)
    {
        if (PackedSgemmF32.IsSupported && t >= 8 && inCh >= 16)
        {
            ConvTranspose1dGemm(x, inCh, t, weight, bias, outCh, kernel, stride, skip, outT, output);
            return;
        }
        Parallel.For(0, outCh, oc =>
        {
            var row = output.AsSpan(oc * outT, outT);
            row.Fill(bias is null ? 0f : bias[oc]);
            for (int ic = 0; ic < inCh; ic++)
            {
                var taps = weight.AsSpan((ic * outCh + oc) * kernel, kernel);
                for (int ti = 0; ti < t; ti++) AddTaps(row, taps, x[ic * t + ti], ti * stride - skip);
            }
        });
    }

    /// <summary>
    /// Stride-1 Conv1d with one filter per channel, zeros beyond both ends and the first tap <paramref name="pad"/> before its own time.
    /// Input and output [channels, t], weight [channels, kernel]. <paramref name="output"/> must not be <paramref name="x"/>.
    /// </summary>
    public static void DepthwiseConv1dPadded(float[] x, int channels, int t, float[] weight, float[] bias, int kernel, int dilation, int pad, float[] output)
    {
        const int block = 4096; // one pass per tap, over a stretch that stays in the first-level cache
        Parallel.For(0, channels, c =>
        {
            var row = x.AsSpan(c * t, t);
            for (int from = 0; from < t; from += block)
            {
                int to = Math.Min(t, from + block);
                var target = output.AsSpan(c * t + from, to - from);
                target.Fill(bias[c]);
                for (int k = 0; k < kernel; k++)
                {
                    int shift = k * dilation - pad, first = Math.Max(from, -shift), end = Math.Min(to, t - shift);
                    if (first >= end) continue;
                    var part = target[(first - from)..(end - from)];
                    TensorPrimitives.MultiplyAdd(row[(first + shift)..(end + shift)], weight[c * kernel + k], part, part);
                }
            }
        });
    }

    /// <summary>
    /// One matrix product gives every input time its <c>kernel</c> output samples in every output channel; a second pass adds the overlapping
    /// pieces into place. The loop above does the same multiplications a handful of samples at a time, once per pair of channels.
    /// </summary>
    private static unsafe void ConvTranspose1dGemm(float[] x, int inCh, int t, float[] weight, float[]? bias, int outCh, int kernel, int stride, int skip, int outT, float[] output)
    {
        const int nr = PackedSgemmF32.Nr;
        int cols = outCh * kernel;
        int rows = Math.Clamp(65536 / cols, 6, 48); // a block's results stay in the cache
        var pool = System.Buffers.ArrayPool<float>.Shared;
        nint packed = (nint)NativeMemory.AlignedAlloc((nuint)(PackedSgemmF32.PackedFloats(cols, inCh) * sizeof(float)), 64);
        float[] pieces = pool.Rent(checked(t * cols));
        try
        {
            Parallel.For(0, (cols + nr - 1) / nr, p =>
            {
                var panel = new Span<float>((float*)packed + (long)p * inCh * nr, inCh * nr);
                int valid = Math.Min(nr, cols - p * nr);
                if (valid < nr) panel.Clear();
                for (int ic = 0; ic < inCh; ic++)
                    weight.AsSpan(ic * cols + p * nr, valid).CopyTo(panel[(ic * nr)..]);
            });
            Parallel.For(0, (t + rows - 1) / rows, b =>
            {
                int t0 = b * rows, m = Math.Min(t, t0 + rows) - t0;
                float[] byTime = pool.Rent(m * inCh);
                for (int ic = 0; ic < inCh; ic++)
                    for (int r = 0, src = ic * t + t0; r < m; r++) byTime[r * inCh + ic] = x[src + r];
                fixed (float* pY = &pieces[t0 * cols], pX = byTime)
                    PackedSgemmF32.GemmSerial(pY, pX, (float*)packed, null, m, cols, inCh);
                pool.Return(byTime);
            });
            Parallel.For(0, outCh, oc =>
            {
                var row = output.AsSpan(oc * outT, outT);
                row.Fill(bias is null ? 0f : bias[oc]);
                for (int ti = 0; ti < t; ti++) AddTaps(row, pieces.AsSpan(ti * cols + oc * kernel, kernel), 1f, ti * stride - skip);
            });
        }
        finally
        {
            NativeMemory.AlignedFree((void*)packed);
            pool.Return(pieces);
        }
    }

    /// <summary>row[at + k] += taps[k] * scale, for the taps that land inside the row.</summary>
    private static void AddTaps(Span<float> row, ReadOnlySpan<float> taps, float scale, int at)
    {
        int from = Math.Max(0, -at), to = Math.Min(taps.Length, row.Length - at);
        if (from >= to) return;
        var target = row.Slice(at + from, to - from);
        if (scale == 1f) TensorPrimitives.Add(target, taps[from..to], target);
        else TensorPrimitives.MultiplyAdd(taps[from..to], scale, target, target);
    }
}
