using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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
    /// <summary>2 bytes per value, rounded to 11 significant bits; the inputs are not rounded. Float32 where <see cref="F16CNative"/> is not available.</summary>
    F16,
    /// <summary>About 1 byte per value, with rounding error.</summary>
    Q8,
    /// <summary>About half a byte per value; only for a matrix that its file has in this form (<see cref="DenseMatrix.FromFile"/>).</summary>
    Q4K,
    /// <summary>As <see cref="Q4K"/>, in the simpler format Q4_0.</summary>
    Q4Zero,
}

/// <summary>
/// A weight matrix of a per-step network, row-major [OutDim, InDim] (torch Linear layout, no bias), stored in one
/// <see cref="DensePrecision"/>. Decode steps are bound by the bytes of weights they read, so a smaller format is faster in
/// about that proportion.
/// </summary>
public sealed class DenseMatrix
{
    /// <summary>
    /// From this many rows on, Q8 weights meet the inputs as floats in the blocked GEMM, and below it as int8. Measured on a Ryzen 5700G on 2027-01-01 with 2304 x 768 values: level at 12 to 16
    /// rows, 1.1 against 2.7 ms at 64, 2.5 against 9 ms at 256 in a program that has just started; once it is warm the two differ by about a fifth. The floats are also the more exact.
    /// </summary>
    private const int ManyRows = 32;

    private readonly float[]? _f32;
    private readonly byte[]? _blocks; // otherwise, in _type
    private readonly DType _type;
    private readonly GgufModel? _file; // or, in _type too, still in the file that is mapped into memory
    private readonly GgufTensorInfo _place;

    public int OutDim { get; }
    public int InDim { get; }
    public DensePrecision Precision { get; }

    private DenseMatrix(int outDim, int inDim, DensePrecision precision, float[]? f32, byte[]? blocks = null, DType type = DType.Float32) =>
        (OutDim, InDim, Precision, _f32, _blocks, _type) = (outDim, inDim, precision, f32, blocks, type);

    private DenseMatrix(int outDim, int inDim, DensePrecision precision, GgufModel file, GgufTensorInfo place) : this(outDim, inDim, precision, null, null, place.DType) =>
        (_file, _place) = (file, place);

    /// <summary>The bytes of a matrix that is not float32, its rows one after the other.</summary>
    internal ReadOnlySpan<byte> Stored => _file is null ? _blocks : _file.GetTensorData(_place);

    /// <summary>Stores <paramref name="data"/> as asked. Q8 needs InDim a multiple of 32 and <see cref="DensePrecision.NativeBf16"/> needs values that fit it exactly; otherwise float32.</summary>
    public static DenseMatrix Create(float[] data, int outDim, int inDim, DensePrecision precision)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (data.Length != (long)outDim * inDim) throw new ArgumentException($"Expected {outDim} x {inDim} values, got {data.Length}.", nameof(data));
        return precision switch
        {
            DensePrecision.Q8 when inDim % 32 == 0 => new DenseMatrix(outDim, inDim, precision, null, Q8_0WeightQuantizer.Quantize(data, outDim, inDim), DType.Q8_0),
            DensePrecision.F16 when F16CNative.IsAvailable => new DenseMatrix(outDim, inDim, precision, null, ToF16(data), DType.Float16),
            DensePrecision.NativeBf16 when Array.TrueForAll(data, value => (BitConverter.SingleToUInt32Bits(value) & 0xFFFF) == 0) => new DenseMatrix(outDim, inDim, precision, null, ToBf16(data), DType.BFloat16),
            DensePrecision.Q4K or DensePrecision.Q4Zero => throw new NotSupportedException("A DenseMatrix takes 4-bit weights from a file only."),
            _ => new DenseMatrix(outDim, inDim, DensePrecision.Float32, data),
        };
    }

    /// <summary>Each value rounded to the nearest bfloat16, halfway ones to the even one. A value that is one already stays the same.</summary>
    private static byte[] ToBf16(float[] data)
    {
        var bytes = GC.AllocateUninitializedArray<byte>(data.Length * 2);
        var half = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < data.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(data[i]);
            half[i] = (ushort)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }
        return bytes;
    }

    private static byte[] ToF16(float[] data)
    {
        var bytes = GC.AllocateUninitializedArray<byte>(data.Length * 2);
        TensorPrimitives.ConvertToHalf(data, MemoryMarshal.Cast<byte, Half>(bytes.AsSpan()));
        return bytes;
    }

    /// <summary>The precision that a voice's environment switch asks for: <c>1</c> is Q8, <c>16</c> is 16-bit floats and <c>0</c> is float32; unset or anything else is <paramref name="otherwise"/>.</summary>
    public static DensePrecision PrecisionFrom(string environmentVariable, DensePrecision otherwise) => Environment.GetEnvironmentVariable(environmentVariable) switch
    {
        "1" => DensePrecision.Q8,
        "16" => DensePrecision.F16,
        "0" => DensePrecision.Float32,
        _ => otherwise,
    };

    /// <summary>A matrix that is Q8_0, Q4_K, Q4_0 or bfloat16 in its file already, used as it is: nothing is rounded again.</summary>
    /// <param name="blocks">The rows one after the other.</param>
    public static DenseMatrix FromStored(byte[] blocks, DType type, int outDim, int inDim)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        if ((type == DType.BFloat16 ? DensePrecision.NativeBf16 : AsStored(type, inDim)) is not { } precision) throw new NotSupportedException($"A DenseMatrix does not take {inDim} inputs in {type} as they are.");
        if (blocks.Length != outDim * DTypeInfo.ByteSize(inDim, type)) throw new ArgumentException($"{blocks.Length} bytes are not {outDim} x {inDim} values in {type}.", nameof(blocks));
        return new DenseMatrix(outDim, inDim, precision, null, blocks, type);
    }

    /// <summary>A matrix of a GGUF file, which must stay open. Q8_0, Q4_K and Q4_0 are read where they are, without a copy; other formats are stored as <paramref name="otherwise"/>.</summary>
    public static DenseMatrix FromFile(GgufModel file, string name, int outDim, int inDim, DensePrecision otherwise = DensePrecision.NativeBf16)
    {
        ArgumentNullException.ThrowIfNull(file);
        return FromFile(file, file.FindTensor(name) ?? throw new InvalidDataException($"The file has no tensor '{name}'."), outDim, inDim, otherwise);
    }

    /// <inheritdoc cref="FromFile(GgufModel, string, int, int, DensePrecision)"/>
    public static DenseMatrix FromFile(GgufModel file, GgufTensorInfo place, int outDim, int inDim, DensePrecision otherwise = DensePrecision.NativeBf16)
    {
        if (place.ElementCount != (long)outDim * inDim) throw new InvalidDataException($"Tensor '{place.Name}' has {place.ElementCount} values instead of {outDim} x {inDim}.");
        if (AsStored(place.DType, inDim) is { } precision) return new DenseMatrix(outDim, inDim, precision, file, place);
        if (place.DType == DType.BFloat16 && otherwise == DensePrecision.NativeBf16) return FromStored(file.GetTensorData(place).ToArray(), DType.BFloat16, outDim, inDim);
        if (place.DType == DType.Float16 && otherwise == DensePrecision.F16 && F16CNative.IsAvailable) return new DenseMatrix(outDim, inDim, otherwise, file, place);
        var data = new float[place.ElementCount];
        Dequantize.ToFloat32(file.GetTensorData(place), data, place.DType, place.ElementCount);
        return Create(data, outDim, inDim, otherwise);
    }

    /// <summary>The precision of a stored format that is used as it is, or null.</summary>
    private static DensePrecision? AsStored(DType type, int inDim) => type switch
    {
        DType.Q8_0 when inDim % 32 == 0 => DensePrecision.Q8,
        DType.Q4_K when inDim % 256 == 0 => DensePrecision.Q4K,
        DType.Q4_0 when inDim % 32 == 0 => DensePrecision.Q4Zero,
        _ => null,
    };

    /// <summary>One row as floats, such as the embedding of one token.</summary>
    public float[] Row(int row)
    {
        var values = new float[InDim];
        Row(row, values);
        return values;
    }

    /// <summary>As <see cref="Row(int)"/>, into memory of the caller's.</summary>
    public void Row(int row, Span<float> values)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, OutDim);
        if (_f32 is not null)
        {
            _f32.AsSpan(row * InDim, InDim).CopyTo(values);
            return;
        }
        int size = (int)DTypeInfo.ByteSize(InDim, _type);
        Dequantize.ToFloat32(Stored.Slice(row * size, size), values, _type, InDim);
    }

    /// <summary>y = W x. Every float32 output is one managed dot product, so the result does not depend on the thread count.</summary>
    public float[] Apply(float[] x) => Apply(x, Range.All);

    /// <summary>As <see cref="Apply(float[])"/>, for these outputs only: a head of which only some tokens can follow need not work out the others.</summary>
    public float[] Apply(float[] x, Range outputs)
    {
        ArgumentNullException.ThrowIfNull(x);
        if (x.Length != InDim) throw new ArgumentException($"Expected {InDim} inputs, got {x.Length}.", nameof(x));
        (int first, int count) = outputs.GetOffsetAndLength(OutDim);
        var y = new float[count];
        if (_f32 is null && _type != DType.BFloat16)
        {
            ApplyBlocks(x, y, 1, first, count);
            return y;
        }
        bool small = (long)count * InDim < 1 << 19;
        if (_f32 is null)
        {
            const int Rows = 32;
            if (small) ApplyBf16(x, y, first, 0, count);
            else Parallel.For(0, (count + Rows - 1) / Rows, b => ApplyBf16(x, y, first, b * Rows, Math.Min(count, (b + 1) * Rows)));
            return y;
        }
        float[] w = _f32!;
        int inDim = InDim;
        if (small)
        {
            for (int o = 0; o < y.Length; o++) y[o] = TensorPrimitives.Dot(w.AsSpan((first + o) * inDim, inDim), x);
            return y;
        }
        const int Block = 64;
        Parallel.For(0, (count + Block - 1) / Block, b =>
        {
            int to = Math.Min(y.Length, (b + 1) * Block);
            for (int o = b * Block; o < to; o++) y[o] = TensorPrimitives.Dot(w.AsSpan((first + o) * inDim, inDim), x);
        });
        return y;
    }

    // Each block of rows pins its own spans for the whole call, so nothing pinned crosses a thread.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private unsafe void ApplyBf16(float[] x, float[] y, int first, int from, int to)
    {
        fixed (byte* wp = Stored)
        fixed (float* xp = x)
            for (int o = from; o < to; o++) y[o] = SimdKernels.DotBF16((ushort*)wp + (long)(first + o) * InDim, xp, InDim);
    }

    /// <summary>
    /// Y = X W^T for <paramref name="rows"/> rows at once ([rows, InDim] to [rows, OutDim]), which reads each weight once for all of
    /// them. Float32 goes through the packed GEMM, so its last bits can differ from <see cref="Apply"/>.
    /// </summary>
    public void ApplyRows(ReadOnlySpan<float> input, Span<float> output, int rows)
    {
        if (input.Length < (long)rows * InDim || output.Length < (long)rows * OutDim) throw new ArgumentException("DenseMatrix: input or output too small.");
        if (_f32 is not null) DenseKernels.LinearBatchedNoBias(input, _f32, output, rows, InDim, OutDim);
        else ApplyBlocks(input, output, rows, 0, OutDim);
    }

    // Not inlined: the pinned regions must stay in this frame while the parallel mat-vec runs (see DenseKernels.LinearBatchedNoBias).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private unsafe void ApplyBlocks(ReadOnlySpan<float> x, Span<float> y, int rows, int first, int count)
    {
        fixed (byte* wp = Stored)
        fixed (float* xp = x, yp = y)
        {
            byte* weights = wp + first * DTypeInfo.ByteSize(InDim, _type);
            int many = _type switch { DType.BFloat16 => 2, DType.Float16 => 8, _ => ManyRows };
            if (rows >= many && PackedSgemmF32.CanGemmStreaming(_type, InDim)) PackedSgemmF32.GemmQuant(yp, xp, weights, _type, rows, count, InDim);
            else if (_type == DType.Float16) ApplyF16(xp, yp, (ushort*)weights, rows, count);
            else if (_type == DType.Q8_0) SimdKernels.MatMulFloatInputs(yp, weights, xp, rows, count, InDim, _type);
            else MultiTokenMatVec.MatVec(yp, weights, xp, rows, count, InDim, _type);
        }
    }

    // Every weight row meets all input rows while it is in the cache.
    private unsafe void ApplyF16(float* x, float* y, ushort* weights, int rows, int count)
    {
        const int Block = 32;
        int inDim = InDim;
        Parallel.For(0, (count + Block - 1) / Block, b =>
        {
            int to = Math.Min(count, (b + 1) * Block);
            for (int o = b * Block; o < to; o++)
                for (int r = 0; r < rows; r++) y[(long)r * count + o] = F16CNative.Dot(x + (long)r * inDim, weights + (long)o * inDim, inDim);
        });
    }
}
