using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// An F32 linear layer (<c>y = x @ W^T + b</c>, torch <c>nn.Linear</c> layout: W row-major
/// [outDim, inDim]) whose weight is packed once into <see cref="PackedSgemmF32"/>'s panel layout, so
/// every call runs the blocked GEMM over all <c>m</c> rows at once. The packed copy replaces the
/// source array (only the native panels are kept). Without AVX2+FMA it keeps the plain weight and
/// falls back to one mat-vec per row. <see cref="Stored"/> keeps a file's own type instead, for a quarter of the memory with Q8_0.
/// </summary>
public sealed unsafe class PackedLinearF32 : IDisposable
{
    private float* _packed;
    private byte* _stored;
    private byte* _q8;
    private readonly DType _storedType;
    private readonly float[]? _plain;

    public int OutDim { get; }
    public int InDim { get; }
    public float[]? Bias { get; }

    public PackedLinearF32(float[] weight, float[]? bias, int outDim, int inDim)
    {
        if (weight.Length != (long)outDim * inDim)
            throw new ArgumentException($"PackedLinearF32: weight has {weight.Length} floats, expected {outDim}x{inDim}.");
        if (bias is not null && bias.Length != outDim)
            throw new ArgumentException($"PackedLinearF32: bias has {bias.Length} floats, expected {outDim}.");
        (OutDim, InDim, Bias) = (outDim, inDim, bias);
        if (PackedSgemmF32.IsSupported)
            fixed (float* wp = weight) _packed = PackedSgemmF32.PackWeights(wp, outDim, inDim);
        else
            _plain = weight;
    }

    /// <summary>A layer packed straight from a file in memory, without an array in between.</summary>
    /// <param name="turned">The weight is [inDim, outDim], as ONNX files have those of MatMul.</param>
    public static PackedLinearF32 From(ReadOnlySpan<float> weight, float[]? bias, int outDim, int inDim, bool turned = false)
    {
        if (weight.Length != (long)outDim * inDim) throw new ArgumentException($"PackedLinearF32: weight has {weight.Length} floats, expected {outDim}x{inDim}.", nameof(weight));
        if (bias is not null && bias.Length != outDim) throw new ArgumentException($"PackedLinearF32: bias has {bias.Length} floats, expected {outDim}.", nameof(bias));
        if (PackedSgemmF32.IsSupported)
            fixed (float* wp = weight)
                return new(turned ? PackedSgemmF32.PackWeightsStrided(wp, outDim, inDim, 1, outDim) : PackedSgemmF32.PackWeights(wp, outDim, inDim), bias, outDim, inDim);
        var rows = new float[weight.Length];
        for (int i = 0; i < rows.Length; i++) rows[i] = turned ? weight[i % inDim * outDim + i / inDim] : weight[i];
        return new(rows, bias, outDim, inDim);
    }

    private PackedLinearF32(float* packed, float[]? bias, int outDim, int inDim)
    {
        _packed = packed;
        (Bias, OutDim, InDim) = (bias, outDim, inDim);
    }

    private PackedLinearF32(DType type, byte* stored, float[]? bias, int outDim, int inDim)
    {
        _stored = stored;
        (_storedType, Bias, OutDim, InDim) = (type, bias, outDim, inDim);
    }

    /// <summary>
    /// A layer whose weight stays in the type it is stored in; <see cref="PackedSgemmF32.GemmQuant"/> unpacks it piece by piece in every call. The rows are copied, one
    /// part after the other, so that a layer can be put together from several tensors and does not need the file afterwards.
    /// </summary>
    /// <param name="parts">Where each tensor's rows start, and how many it has. All are of <paramref name="type"/> and <paramref name="inDim"/> wide.</param>
    public static PackedLinearF32 Stored(DType type, ReadOnlySpan<(nint Rows, int Count)> parts, float[]? bias, int inDim)
    {
        if (!PackedSgemmF32.CanGemmStreaming(type, inDim)) throw new NotSupportedException($"PackedLinearF32: {type} weights of {inDim} inputs cannot stay as they are stored.");
        long rowBytes = (long)(inDim / DTypeInfo.BlockSize(type)) * DTypeInfo.BytesPerBlock(type);
        int outDim = 0;
        foreach (var part in parts) outDim += part.Count;
        if (bias is not null && bias.Length != outDim)
            throw new ArgumentException($"PackedLinearF32: bias has {bias.Length} floats, expected {outDim}.");
        byte* stored = (byte*)NativeMemory.AlignedAlloc((nuint)(outDim * rowBytes), 64), to = stored;
        foreach (var (rows, count) in parts)
        {
            Buffer.MemoryCopy((void*)rows, to, count * rowBytes, count * rowBytes);
            to += count * rowBytes;
        }
        return new PackedLinearF32(type, stored, bias, outDim, inDim);
    }

    private PackedLinearF32(byte* q8, float[]? bias, int outDim, int inDim)
    {
        _q8 = q8;
        (Bias, OutDim, InDim) = (bias, outDim, inDim);
    }

    /// <summary>
    /// A layer whose Q8_0 weights stay in 8 bits but in the order the kernel reads them (<see cref="PackedSgemmF32.GemmQ8"/>): the same bits as with a float copy, in 1.125 bytes a weight instead of 4. For a
    /// network that meets some tens of rows at a time.
    /// </summary>
    /// <param name="blocks">The rows one after the other, as in the file. They are copied.</param>
    public static PackedLinearF32 InQ8(ReadOnlySpan<byte> blocks, float[]? bias, int outDim, int inDim)
    {
        if (!PackedSgemmF32.CanGemmQuant(DType.Q8_0, inDim)) throw new NotSupportedException($"PackedLinearF32: Q8_0 weights of {inDim} inputs cannot stay in 8 bits.");
        if (blocks.Length != outDim * DTypeInfo.ByteSize(inDim, DType.Q8_0))
            throw new ArgumentException($"PackedLinearF32: {blocks.Length} bytes are not {outDim}x{inDim} values in Q8_0.", nameof(blocks));
        if (bias is not null && bias.Length != outDim) throw new ArgumentException($"PackedLinearF32: bias has {bias.Length} floats, expected {outDim}.", nameof(bias));
        fixed (byte* from = blocks) return new PackedLinearF32(PackedSgemmF32.PackQ8(from, outDim, inDim), bias, outDim, inDim);
    }

    /// <summary>output[m, OutDim] = input[m, InDim] @ W^T (+ bias).</summary>
    public void Forward(ReadOnlySpan<float> input, Span<float> output, int m)
    {
        if (m <= 0) return;
        if (input.Length < (long)m * InDim || output.Length < (long)m * OutDim)
            throw new ArgumentException("PackedLinearF32.Forward: input/output span too small.");
        ObjectDisposedException.ThrowIf(_packed == null && _stored == null && _q8 == null && _plain is null, this);
        fixed (float* xp = input, yp = output, bp = Bias)
        {
            if (_packed != null)
            {
                PackedSgemmF32.Gemm(yp, xp, _packed, bp, m, OutDim, InDim);
                // The finalizer frees _packed. Without this, `this` is unreachable once _packed has been read, so a GC
                // during the parallel GEMM could free the panels it is still reading (use after free: garbage, NaN or an
                // access violation in RunTile) whenever the caller holds no other reference.
                GC.KeepAlive(this);
                return;
            }
            if (_q8 != null)
            {
                PackedSgemmF32.GemmQ8(yp, xp, _q8, bp, m, OutDim, InDim);
                GC.KeepAlive(this);
                return;
            }
            if (_stored != null)
            {
                PackedSgemmF32.GemmQuant(yp, xp, _stored, _storedType, m, OutDim, InDim, bp);
                GC.KeepAlive(this);
                return;
            }
            fixed (float* wp = _plain)
                for (int r = 0; r < m; r++)
                    SimdKernels.MatVecF32(yp + (long)r * OutDim, wp, xp + (long)r * InDim, OutDim, InDim);
        }
        if (Bias is not null)
            for (int r = 0; r < m; r++)
            {
                var row = output.Slice(r * OutDim, OutDim);
                TensorPrimitives.Add(row, Bias, row);
            }
    }

    /// <summary><see cref="Forward"/> on the calling thread, for callers that already spread their own rows over the threads.</summary>
    public void ForwardSerial(ReadOnlySpan<float> input, Span<float> output, int m)
    {
        if (_packed == null) { Forward(input, output, m); return; }
        if (input.Length < (long)m * InDim || output.Length < (long)m * OutDim)
            throw new ArgumentException("PackedLinearF32.ForwardSerial: input/output span too small.");
        fixed (float* xp = input, yp = output, bp = Bias) PackedSgemmF32.GemmSerial(yp, xp, _packed, bp, m, OutDim, InDim);
        GC.KeepAlive(this);
    }

    public void Dispose()
    {
        Free();
        GC.SuppressFinalize(this);
    }

    ~PackedLinearF32() => Free();

    private void Free()
    {
        if (_packed != null) NativeMemory.AlignedFree(_packed);
        if (_stored != null) NativeMemory.AlignedFree(_stored);
        if (_q8 != null) NativeMemory.AlignedFree(_q8);
        _packed = null;
        _stored = null;
        _q8 = null;
    }
}
