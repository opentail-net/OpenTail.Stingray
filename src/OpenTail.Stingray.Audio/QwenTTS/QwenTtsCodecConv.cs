using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>
/// The codec's convolutions on time-major rows [t][channels], as batched matrix products (<see cref="DenseKernels.LinearBatchedNoBias"/>,
/// which packs each weight once): a row of the product is one output time.
/// </summary>
internal static class QwenTtsCodecConv
{
    // Patch floats gathered and multiplied at a go: small enough to stay in the last-level cache.
    private const int PatchFloats = 1 << 19;

    private static readonly ConditionalWeakTable<float[], float[]> s_phaseWeights = new();

    /// <summary>
    /// Causal Conv1d with weight [outCh, kernel, inCh], the output as long as the input.
    /// An optional residual is updated in place. Alternatively, destination rows can be overwritten
    /// or allocated on first use. Neither buffer may share rows with input.
    /// </summary>
    public static float[][] Causal(float[][] input, float[] weightT, float[] bias, int inCh, int outCh,
        int kernel, int dilation, float[][]? residual = null, float[][]? destination = null)
    {
        int t = input.Length, cols = kernel * inCh, padLeft = (kernel - 1) * dilation;
        if (residual is not null && residual.Length != t)
            throw new ArgumentException("Residual length must match the convolution output.", nameof(residual));
        if (ReferenceEquals(input, residual))
            throw new ArgumentException("Residual and convolution input must use different rows.", nameof(residual));
        if (destination is not null && (residual is not null || destination.Length != t || ReferenceEquals(input, destination)))
            throw new ArgumentException("Destination must be separate from the input and match its length, with no residual.", nameof(destination));
        var output = residual ?? destination ?? new float[t][];
        int block = Math.Clamp(PatchFloats / cols, 1, Math.Max(1, t));
        var pool = System.Buffers.ArrayPool<float>.Shared;
        float[] patches = pool.Rent(block * cols), y = pool.Rent(block * outCh);
        for (int first = 0; first < t; first += block)
        {
            int count = Math.Min(block, t - first);
            Parallel.For(0, count, r =>
            {
                for (int k = 0; k < kernel; k++)
                {
                    int from = first + r - padLeft + k * dilation;
                    var tap = patches.AsSpan(r * cols + k * inCh, inCh);
                    if (from < 0) tap.Clear();
                    else input[from].AsSpan(0, inCh).CopyTo(tap);
                }
            });
            DenseKernels.LinearBatchedNoBias(patches, weightT, y, count, cols, outCh);
            for (int r = 0; r < count; r++)
            {
                var product = y.AsSpan(r * outCh, outCh);
                if (residual is null)
                {
                    var row = output[first + r] ??= new float[outCh];
                    TensorPrimitives.Add(product, bias, row);
                }
                else
                {
                    var row = residual[first + r].AsSpan(0, outCh);
                    TensorPrimitives.Add(product, bias, product);
                    TensorPrimitives.Add(row, product, row);
                }
            }
        }
        pool.Return(patches);
        pool.Return(y);
        return output;
    }

    /// <summary>
    /// Causal ConvTranspose1d with weight [inCh, kernel, outCh], <c>kernel - stride</c> times cut from the right:
    /// <c>stride</c> output times per input time.
    /// </summary>
    public static float[][] Transposed(float[][] input, float[] weightT, float[] bias, int inCh, int outCh, int kernel, int stride)
    {
        int t = input.Length;
        int taps = (kernel + stride - 1) / stride;
        int cols = taps * inCh, rows = stride * outCh;
        // One product row per (phase, channel): the rows of a phase lie together, so they are an output time as they come.
        var phase = s_phaseWeights.GetValue(weightT, w =>
        {
            var flat = new float[rows * cols];
            Parallel.For(0, stride, p =>
            {
                for (int oc = 0; oc < outCh; oc++)
                    for (int j = 0; j < taps && p + j * stride < kernel; j++)
                        for (int ic = 0; ic < inCh; ic++)
                            flat[(p * outCh + oc) * cols + j * inCh + ic] = w[(ic * kernel + p + j * stride) * outCh + oc];
            });
            return flat;
        });

        var output = new float[t * stride][];
        int block = Math.Clamp(PatchFloats / Math.Max(cols, rows), 1, Math.Max(1, t));
        var pool = System.Buffers.ArrayPool<float>.Shared;
        float[] patches = pool.Rent(block * cols), y = pool.Rent(block * rows);
        for (int first = 0; first < t; first += block)
        {
            int count = Math.Min(block, t - first);
            for (int r = 0; r < count; r++)
                for (int j = 0; j < taps; j++)
                {
                    var tap = patches.AsSpan(r * cols + j * inCh, inCh);
                    if (first + r - j < 0) tap.Clear();
                    else input[first + r - j].AsSpan(0, inCh).CopyTo(tap);
                }
            DenseKernels.LinearBatchedNoBias(patches, phase, y, count, cols, rows);
            for (int r = 0; r < count * stride; r++)
            {
                var row = new float[outCh];
                TensorPrimitives.Add(y.AsSpan(r * outCh, outCh), bias, row);
                output[first * stride + r] = row;
            }
        }
        pool.Return(patches);
        pool.Return(y);
        return output;
    }
}
