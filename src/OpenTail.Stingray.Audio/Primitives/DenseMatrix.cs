using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>How a <see cref="DenseMatrix"/> stores its weights.</summary>
public enum DensePrecision
{
    /// <summary>4 bytes per value.</summary>
    Float32,
    /// <summary>2 bytes per value, used only when that loses nothing (a checkpoint stored as bfloat16); otherwise float32.</summary>
    NativeBf16,
    /// <summary>About 1 byte per value, with rounding error.</summary>
    Q8,
}

/// <summary>
/// A weight matrix of a per-step network, row-major [OutDim, InDim] (torch Linear layout, no bias), stored in one
/// <see cref="DensePrecision"/>. Decode steps are bound by the bytes of weights they read, so a smaller format is faster in
/// about that proportion.
/// </summary>
public sealed class DenseMatrix
{
    private readonly float[]? _f32;
    private readonly ushort[]? _bf16;
    private readonly byte[]? _q8;

    public int OutDim { get; }
    public int InDim { get; }
    public DensePrecision Precision => _q8 is not null ? DensePrecision.Q8 : _bf16 is not null ? DensePrecision.NativeBf16 : DensePrecision.Float32;

    private DenseMatrix(int outDim, int inDim, float[]? f32, ushort[]? bf16, byte[]? q8)
    {
        OutDim = outDim;
        InDim = inDim;
        _f32 = f32;
        _bf16 = bf16;
        _q8 = q8;
    }

    /// <summary>Stores <paramref name="data"/> as asked. Q8 needs InDim a multiple of 32 and bfloat16 needs values that fit it exactly; otherwise float32.</summary>
    public static DenseMatrix Create(float[] data, int outDim, int inDim, DensePrecision precision)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (data.Length != (long)outDim * inDim) throw new ArgumentException($"Expected {outDim} x {inDim} values, got {data.Length}.", nameof(data));
        if (precision == DensePrecision.Q8 && inDim % 32 == 0)
            return new DenseMatrix(outDim, inDim, null, null, Q8_0WeightQuantizer.Quantize(data, outDim, inDim));
        if (precision == DensePrecision.NativeBf16 && TryToBf16(data) is { } half)
            return new DenseMatrix(outDim, inDim, null, half, null);
        return new DenseMatrix(outDim, inDim, data, null, null);
    }

    /// <summary>A matrix that is Q8_0 in its file already, used as it is: nothing is rounded again.</summary>
    /// <param name="blocks">The rows one after the other, 34 bytes for every 32 values.</param>
    public static DenseMatrix FromQ8(byte[] blocks, int outDim, int inDim)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        if (inDim % 32 != 0 || blocks.Length != Q8_0WeightQuantizer.ByteSize(outDim, inDim)) throw new ArgumentException($"{blocks.Length} bytes are not {outDim} x {inDim} values in Q8_0.", nameof(blocks));
        return new DenseMatrix(outDim, inDim, null, null, blocks);
    }

    /// <summary>One row as floats, such as the embedding of one token.</summary>
    public float[] Row(int row)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, OutDim);
        if (_f32 is not null) return _f32.AsSpan(row * InDim, InDim).ToArray();
        var type = _q8 is not null ? DType.Q8_0 : DType.BFloat16;
        ReadOnlySpan<byte> bytes = _q8 is not null ? _q8 : System.Runtime.InteropServices.MemoryMarshal.AsBytes(_bf16.AsSpan());
        int size = (int)DTypeInfo.ByteSize(InDim, type);
        var values = new float[InDim];
        Dequantize.ToFloat32(bytes.Slice(row * size, size), values, type, InDim);
        return values;
    }

    /// <summary>The upper half of every value, or null when any lower half is not zero.</summary>
    private static ushort[]? TryToBf16(float[] data)
    {
        var half = GC.AllocateUninitializedArray<ushort>(data.Length);
        for (int i = 0; i < data.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(data[i]);
            if ((bits & 0xFFFF) != 0) return null;
            half[i] = (ushort)(bits >> 16);
        }
        return half;
    }

    /// <summary>y = W x. Every float32 output is one managed dot product, so the result does not depend on the thread count.</summary>
    public float[] Apply(float[] x)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (x.Length != InDim) throw new ArgumentException($"Expected {InDim} inputs, got {x.Length}.", nameof(x));
        var y = new float[OutDim];
        if (_q8 is not null)
        {
            ApplyQ8(x, y, 1);
            return y;
        }
        if (_bf16 is not null)
        {
            const int Rows = 32;
            if (_bf16.Length < 1 << 19) ApplyBf16(x, y, 0, OutDim);
            else Parallel.For(0, (OutDim + Rows - 1) / Rows, b => ApplyBf16(x, y, b * Rows, Math.Min(OutDim, (b + 1) * Rows)));
            return y;
        }
        float[] w = _f32!;
        int inDim = InDim;
        if (w.Length < 1 << 19)
        {
            for (int o = 0; o < y.Length; o++) y[o] = TensorPrimitives.Dot(w.AsSpan(o * inDim, inDim), x);
            return y;
        }
        const int Block = 64;
        Parallel.For(0, (OutDim + Block - 1) / Block, b =>
        {
            int to = Math.Min(y.Length, (b + 1) * Block);
            for (int o = b * Block; o < to; o++) y[o] = TensorPrimitives.Dot(w.AsSpan(o * inDim, inDim), x);
        });
        return y;
    }

    // Each block of rows pins its own spans for the whole call, so nothing pinned crosses a thread.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private unsafe void ApplyBf16(float[] x, float[] y, int from, int to)
    {
        fixed (ushort* wp = _bf16)
        fixed (float* xp = x)
            for (int o = from; o < to; o++) y[o] = SimdKernels.DotBF16(wp + (long)o * InDim, xp, InDim);
    }

    /// <summary>
    /// Y = X W^T for <paramref name="rows"/> rows at once ([rows, InDim] to [rows, OutDim]), which reads each weight once for all of
    /// them. Float32 goes through the packed GEMM, so its last bits can differ from <see cref="Apply"/>.
    /// </summary>
    public void ApplyRows(ReadOnlySpan<float> input, Span<float> output, int rows)
    {
        if (input.Length < (long)rows * InDim || output.Length < (long)rows * OutDim) throw new ArgumentException("DenseMatrix: input or output too small.");
        if (_q8 is not null) ApplyQ8(input, output, rows);
        else if (_f32 is not null) DenseKernels.LinearBatchedNoBias(input, _f32, output, rows, InDim, OutDim);
        else
            for (int r = 0; r < rows; r++) Apply(input.Slice(r * InDim, InDim).ToArray()).CopyTo(output[(r * OutDim)..]);
    }

    // Not inlined: the pinned regions must stay in this frame while the parallel mat-vec runs (see DenseKernels.LinearBatchedNoBias).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private unsafe void ApplyQ8(ReadOnlySpan<float> x, Span<float> y, int rows)
    {
        fixed (byte* wp = _q8)
        fixed (float* xp = x, yp = y)
            MultiTokenMatVec.MatVec(yp, wp, xp, rows, OutDim, InDim, DType.Q8_0);
    }
}
