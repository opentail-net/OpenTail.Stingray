using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Strided, dilated and transposed 1-D convolutions on channel rows, as matrix products over a weight packed once per weight array.
/// For codecs that stream: a chunk often yields a single output time, where repacking the weight on every call (as
/// <see cref="HifiGanKernels.Conv1dPadded(float[], int, int, float[], float[], int, int, int, int, float[])"/> does) would cost more than
/// the product. The packed copy is as large as the weight and lives as long as the weight array, which must not change after first use.
/// </summary>
public static class PackedConvKernels
{
    // Patch floats gathered and multiplied at a go: small enough to stay in the last-level cache.
    private const int PatchFloats = 1 << 19;

    private static readonly ConditionalWeakTable<float[][][], PackedLinearF32> s_conv = new();
    private static readonly ConditionalWeakTable<float[][][], PackedLinearF32> s_transposed = new();

    /// <summary>
    /// Unpadded Conv1d: <c>out[oc][t] = bias[oc] + sum weight[oc][ic][k] * input[ic][t*stride + k*dilation]</c> for <paramref name="outFrames"/> times.
    /// </summary>
    public static float[][] Conv1d(float[][] input, float[][][] weight, float[]? bias, int stride, int dilation, int outFrames)
    {
        int inCh = input.Length, outCh = weight.Length, kernel = weight[0][0].Length;
        int cols = inCh * kernel;
        var packed = s_conv.GetValue(weight, static w =>
        {
            // Column k*inCh+ic, so that one tap of a patch is one time of the input.
            int oCh = w.Length, iCh = w[0].Length, len = w[0][0].Length;
            var flat = new float[oCh * iCh * len];
            Parallel.For(0, oCh, oc =>
            {
                for (int ic = 0; ic < iCh; ic++)
                    for (int k = 0; k < len; k++) flat[(oc * len + k) * iCh + ic] = w[oc][ic][k];
            });
            return new PackedLinearF32(flat, null, oCh, iCh * len);
        });
        if (packed.OutDim != outCh || packed.InDim != cols)
            throw new ArgumentException("PackedConvKernels.Conv1d: weight does not match the input.");

        return Product(packed, outFrames, outCh, bias, (first, count, patches) =>
        {
            Parallel.For(0, kernel, k =>
            {
                for (int ic = 0; ic < inCh; ic++)
                {
                    var src = input[ic];
                    int from = first * stride + k * dilation;
                    for (int r = 0, dst = k * inCh + ic; r < count; r++, dst += cols) patches[dst] = src[from + r * stride];
                }
            });
        });
    }

    /// <summary>
    /// ConvTranspose1d with weight [inCh][outCh][kernel], giving the <c>stride</c> output samples of each input time from
    /// <paramref name="firstFrame"/> on: <c>out[oc][(i-firstFrame)*stride+p] = bias[oc] + sum weight[ic][oc][p + j*stride] * input[ic][i-j]</c>.
    /// Times before the input count as zeros.
    /// </summary>
    public static float[][] ConvTranspose1d(float[][] input, float[][][] weight, float[] bias, int stride, int firstFrame)
    {
        int inCh = input.Length, outCh = weight[0].Length, kernel = weight[0][0].Length;
        int taps = (kernel + stride - 1) / stride;
        int cols = taps * inCh, rows = stride * outCh;
        var packed = s_transposed.GetValue(weight, w =>
        {
            // One output row per (phase, channel): a transposed convolution is a plain one with a row of outputs per phase.
            var flat = new float[rows * cols];
            Parallel.For(0, stride, p =>
            {
                for (int oc = 0; oc < outCh; oc++)
                    for (int j = 0; j < taps && p + j * stride < kernel; j++)
                        for (int ic = 0; ic < inCh; ic++) flat[(p * outCh + oc) * cols + j * inCh + ic] = w[ic][oc][p + j * stride];
            });
            return new PackedLinearF32(flat, null, rows, cols);
        });
        if (packed.OutDim != rows || packed.InDim != cols)
            throw new ArgumentException("PackedConvKernels.ConvTranspose1d: weight does not match the input or stride.");

        int frames = input[0].Length - firstFrame;
        var output = new float[outCh][];
        for (int oc = 0; oc < outCh; oc++) output[oc] = new float[frames * stride];

        var patches = new float[frames * cols];
        for (int r = 0; r < frames; r++)
            for (int j = 0; j < taps && firstFrame + r - j >= 0; j++)
                for (int ic = 0; ic < inCh; ic++) patches[r * cols + j * inCh + ic] = input[ic][firstFrame + r - j];
        var y = new float[frames * rows];
        packed.Forward(patches, y, frames);

        Parallel.For(0, outCh, oc =>
        {
            var dst = output[oc];
            float b = bias[oc];
            for (int r = 0; r < frames; r++)
                for (int p = 0; p < stride; p++) dst[r * stride + p] = y[r * rows + p * outCh + oc] + b;
        });
        return output;
    }

    /// <summary>Runs <paramref name="outFrames"/> patches through the packed weight a block at a time, into channel rows.</summary>
    private static float[][] Product(PackedLinearF32 packed, int outFrames, int outCh, float[]? bias, Action<int, int, float[]> gather)
    {
        int cols = packed.InDim;
        var output = new float[outCh][];
        for (int oc = 0; oc < outCh; oc++) output[oc] = new float[outFrames];

        int block = Math.Min(outFrames, Math.Max(PackedSgemmF32.Mc, PatchFloats / cols / PackedSgemmF32.Mc * PackedSgemmF32.Mc));
        if (block <= 0) return output;
        var pool = System.Buffers.ArrayPool<float>.Shared;
        float[] patches = pool.Rent(block * cols), y = pool.Rent(block * outCh);
        for (int first = 0; first < outFrames; first += block)
        {
            int count = Math.Min(block, outFrames - first);
            gather(first, count, patches);
            packed.Forward(patches, y, count);
            Parallel.For(0, outCh, oc =>
            {
                var dst = output[oc].AsSpan(first, count);
                float b = bias?[oc] ?? 0f;
                for (int r = 0; r < count; r++) dst[r] = y[r * outCh + oc] + b;
            });
        }
        pool.Return(patches);
        pool.Return(y);
        return output;
    }
}
