using System.Buffers.Binary;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Encodes a plain float32 weight matrix into the real Q8_0 block format this codebase's own
/// <see cref="OpenTail.Stingray.Cpu.SimdKernels.MatVecQ8_0"/>/<see cref="OpenTail.Stingray.Cpu.SimdKernels.DotQ8_0"/>
/// kernels already consume for GGUF Q8_0 tensors elsewhere in this engine (34 bytes per 32-element
/// block: 2-byte IEEE754 half scale + 32 signed int8 values, symmetric absmax scaling -- the
/// exact same scheme <c>SimdKernels.QuantizeRowToQ8_0</c> already uses for activations, just with
/// an fp16 scale instead of that function's fp32 scratch scale, to match the ON-WEIGHT block
/// format <see cref="OpenTail.Stingray.Cpu.SimdKernels.DotQ8_0"/> actually reads).
///
/// <para><b>Why this exists</b>: Fish Speech's fast-AR sub-network (measured this session's
/// performance pass) was found to be memory-bandwidth-bound on plain-float32 weight reads
/// (~40ms/call, perfectly linear 1-&gt;9 call scaling, ~1.58GB of FP32 weight re-read 9x/frame
/// -&gt; ~39GB/s effective bandwidth at the measured cost -- see docs/audio-review-progress.md's
/// Fish Speech performance-pass entries for the full diagnosis) and was already separately proven
/// numerically safe at Q8_0 precision (cosine ~0.9995 vs. Q4_K_M's ~0.489). Moved here (from its
/// original home in the FishSpeech namespace) once Parler-TTS's decoder needed the exact same
/// technique -- shared per this project's DRY convention (see e.g. `DenseKernels.cs`'s own doc
/// comment for the same rationale after a near-identical duplication was found elsewhere).</para>
/// </summary>
public static class Q8_0WeightQuantizer
{
    /// <summary>Bytes needed to store a [rows, cols] matrix in Q8_0 block format. <paramref name="cols"/> must be a multiple of 32.</summary>
    public static long ByteSize(int rows, int cols)
    {
        if (cols % 32 != 0) throw new ArgumentException($"Q8_0 requires cols % 32 == 0, got {cols}.");
        long bytesPerRow = (cols / 32) * 34L;
        return bytesPerRow * rows;
    }

    /// <summary>Quantizes a flat row-major [rows, cols] float32 matrix into real Q8_0 blocks.</summary>
    public static unsafe byte[] Quantize(float[] source, int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(source.LongLength, (long)rows * cols);
        var dst = new byte[ByteSize(rows, cols)];
        fixed (float* from = source) fixed (byte* to = dst) Quantize(from, rows, cols, to);
        return dst;
    }

    /// <summary>The same, from and to memory outside the heap. <paramref name="target"/> holds <see cref="ByteSize"/> bytes.</summary>
    public static unsafe void Quantize(float* source, int rows, int cols, byte* target)
    {
        int rowBytes = checked((int)ByteSize(1, cols));

        // Rows do not depend on each other: the bytes are the same for any number of threads.
        const int Rows = 16;
        Parallel.For(0, (rows + Rows - 1) / Rows, part =>
        {
            for (int r = part * Rows; r < Math.Min(rows, (part + 1) * Rows); r++)
                QuantizeRow(new ReadOnlySpan<float>(source + (long)r * cols, cols), new Span<byte>(target + (long)r * rowBytes, rowBytes));
        });
    }

    private static void QuantizeRow(ReadOnlySpan<float> row, Span<byte> blocks)
    {
        for (; row.Length > 0; row = row[32..], blocks = blocks[34..])
        {
            float amax = 0f;
            for (int i = 0; i < 32; i++) amax = MathF.Max(amax, MathF.Abs(row[i]));
            float d = amax / 127f, id = d != 0f ? 1f / d : 0f;
            BinaryPrimitives.WriteHalfLittleEndian(blocks, (Half)d);
            for (int i = 0; i < 32; i++) blocks[2 + i] = (byte)(sbyte)Math.Clamp(MathF.Round(row[i] * id), -127f, 127f);
        }
    }

    /// <summary>Quantizes a plain float32 matrix to Q8_0 and wraps it as an <see cref="IQuantWeightRef"/>, for callers that want the shared interface instead of a raw <c>byte[]</c>.</summary>
    public static IQuantWeightRef QuantizeRef(float[] source, int rows, int cols) =>
        new Q8_0BytesWeightRef(Quantize(source, rows, cols));
}

/// <summary>Wraps a managed Q8_0-quantized <c>byte[]</c> (from <see cref="Q8_0WeightQuantizer.Quantize"/>) as an <see cref="IQuantWeightRef"/>.</summary>
public sealed class Q8_0BytesWeightRef : IQuantWeightRef
{
    private readonly byte[] _data;

    public Q8_0BytesWeightRef(byte[] data) => _data = data;

    public unsafe float[] MatVec(float[] input, int inDim, int outDim)
    {
        var output = new float[outDim];
        fixed (byte* wp = _data)
        fixed (float* xp = input, op = output)
        {
            OpenTail.Stingray.Cpu.SimdKernels.MatVecQ8_0(op, wp, xp, outDim, inDim);
        }
        return output;
    }
}
