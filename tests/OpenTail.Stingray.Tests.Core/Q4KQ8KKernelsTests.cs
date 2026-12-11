using System.Runtime.Intrinsics.X86;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Q4KQ8KKernels"/> (Q4_K x Q8_K, ggml's vec_dot port). The AVX2 and scalar ports sum in different orders, so they agree within a
/// relative tolerance. The float reference dequantizes the Q4_K row and the Q8_K activation on its own, independent of the kernels.
/// The four-activation kernel and the matvec must match the single dot bit for bit.
/// </summary>
public sealed unsafe class Q4KQ8KKernelsTests
{
    private const int BlockBytes = 144;

    [Theory]
    [InlineData(256, 101)]
    [InlineData(2048, 102)]
    public void Avx2PortAgreesWithScalarPort(int cols, int seed)
    {
        Assert.SkipUnless(Avx2.IsSupported && Fma.IsSupported, "AVX2 and FMA are required for the AVX2 port.");
        const int rows = 32;
        int nb = cols / 256;
        int bytesPerRow = nb * BlockBytes;
        var rng = new Random(seed);
        byte[] weights = BuildQ4K(rows, cols, rng);
        float[] input = RandomInput(cols, rng);
        byte[] scratch = new byte[SimdKernels.Q8KScratchBytes(cols)];
        var avx = new float[rows];
        var scalar = new float[rows];

        fixed (byte* w = weights)
        fixed (float* x = input)
        fixed (byte* s = scratch)
        {
            SimdKernels.QuantizeRowToQ8K(x, cols, s);
            for (int r = 0; r < rows; r++)
            {
                avx[r] = Q4KQ8KKernels.DotQ4K_Q8K_Avx2(w + (long)r * bytesPerRow, s, nb);
                scalar[r] = Q4KQ8KKernels.DotQ4K_Q8K_Scalar(w + (long)r * bytesPerRow, s, nb);
            }
        }

        Assert.True(Array.Exists(scalar, v => v != 0f), $"cols={cols}: scalar results are all zero, the comparison would prove nothing");
        for (int r = 0; r < rows; r++)
            Assert.True(Math.Abs(avx[r] - scalar[r]) <= 1e-5 * Math.Abs(scalar[r]),
                $"cols={cols} row={r}: AVX2 port gave {avx[r]}, scalar port gave {scalar[r]}");
    }

    [Theory]
    [InlineData(256, 201)]
    [InlineData(2048, 202)]
    public void DotMatchesFloatReferenceOfBothOperands(int cols, int seed)
    {
        const int rows = 16;
        int nb = cols / 256;
        int bytesPerRow = nb * BlockBytes;
        var rng = new Random(seed);
        byte[] weights = BuildQ4K(rows, cols, rng);
        float[] input = RandomInput(cols, rng);
        byte[] scratch = new byte[SimdKernels.Q8KScratchBytes(cols)];
        var fast = new float[rows];
        var scalar = new float[rows];
        var refDot = new double[rows];
        var refSumAbs = new double[rows];

        fixed (byte* w = weights)
        fixed (float* x = input)
        fixed (byte* s = scratch)
        {
            SimdKernels.QuantizeRowToQ8K(x, cols, s);
            for (int r = 0; r < rows; r++)
            {
                fast[r] = Q4KQ8KKernels.DotQ4K_Q8K(w + (long)r * bytesPerRow, s, cols);
                scalar[r] = Q4KQ8KKernels.DotQ4K_Q8K_Scalar(w + (long)r * bytesPerRow, s, nb);
                (refDot[r], refSumAbs[r]) = ReferenceDot(weights.AsSpan(r * bytesPerRow, bytesPerRow), scratch, nb);
            }
        }

        Assert.True(Array.Exists(refDot, v => v != 0.0), $"cols={cols}: reference results are all zero, the comparison would prove nothing");
        Assert.True(Array.Exists(fast, v => v != 0f), $"cols={cols}: kernel results are all zero, the comparison would prove nothing");
        for (int r = 0; r < rows; r++)
        {
            double tolerance = 1e-4 * refSumAbs[r];
            Assert.True(Math.Abs(fast[r] - refDot[r]) <= tolerance,
                $"cols={cols} row={r}: DotQ4K_Q8K gave {fast[r]}, float reference {refDot[r]}, tolerance {tolerance}");
            Assert.True(Math.Abs(scalar[r] - refDot[r]) <= tolerance,
                $"cols={cols} row={r}: scalar port gave {scalar[r]}, float reference {refDot[r]}, tolerance {tolerance}");
        }
    }

    [Theory]
    [InlineData(256, 301)]
    [InlineData(2048, 302)]
    public void FourActivationsMatchFourSingleDotsBitForBit(int cols, int seed)
    {
        const int rows = 32;
        int nb = cols / 256;
        int scratchBytes = SimdKernels.Q8KScratchBytes(cols);
        int bytesPerRow = nb * BlockBytes;
        var rng = new Random(seed);
        byte[] weights = BuildQ4K(rows, cols, rng);
        float[] inputs = RandomInput(4 * cols, rng);
        byte[] scratch = new byte[4 * scratchBytes];
        int nonZero = 0;

        fixed (byte* w = weights)
        fixed (float* x = inputs)
        fixed (byte* s = scratch)
        {
            for (int k = 0; k < 4; k++)
                SimdKernels.QuantizeRowToQ8K(x + k * cols, cols, s + k * scratchBytes);

            for (int r = 0; r < rows; r++)
            {
                byte* row = w + (long)r * bytesPerRow;
                Q4KQ8KKernels.DotQ4K_Q8K_4In(row, s, s + scratchBytes, s + 2 * scratchBytes, s + 3 * scratchBytes, cols,
                    out float r0, out float r1, out float r2, out float r3);
                float[] got = [r0, r1, r2, r3];
                for (int k = 0; k < 4; k++)
                {
                    float expected = Q4KQ8KKernels.DotQ4K_Q8K(row, s + k * scratchBytes, cols);
                    if (expected != 0f) nonZero++;
                    Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(got[k]),
                        $"cols={cols} row={r} activation={k}: single dot gave {expected}, four-activation kernel gave {got[k]}");
                }
            }
        }

        Assert.True(nonZero > 0, $"cols={cols}: every expected value is zero, the comparison would prove nothing");
    }

    [Theory]
    [InlineData(7, 256, 401)]
    [InlineData(64, 2048, 402)]
    [InlineData(513, 2048, 403)]
    public void MatVecMatchesSingleDotPerRowBitForBit(int rows, int cols, int seed)
    {
        int nb = cols / 256;
        int bytesPerRow = nb * BlockBytes;
        var rng = new Random(seed);
        byte[] weights = BuildQ4K(rows, cols, rng);
        float[] input = RandomInput(cols, rng);
        var actual = new float[rows];
        var expected = new float[rows];
        byte[] scratch = new byte[SimdKernels.Q8KScratchBytes(cols)];

        fixed (byte* w = weights)
        fixed (float* x = input)
        fixed (float* o = actual)
        fixed (byte* s = scratch)
        {
            Q4KQ8KKernels.MatVecQ4K_Q8K(o, w, x, rows, cols);
            SimdKernels.QuantizeRowToQ8K(x, cols, s);
            for (int r = 0; r < rows; r++)
                expected[r] = Q4KQ8KKernels.DotQ4K_Q8K(w + (long)r * bytesPerRow, s, cols);
        }

        Assert.True(Array.Exists(expected, v => v != 0f), $"rows={rows} cols={cols}: expected output is all zero, the comparison would prove nothing");
        for (int r = 0; r < rows; r++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[r]) == BitConverter.SingleToInt32Bits(actual[r]),
                $"rows={rows} cols={cols} row={r}: per-row dot gave {expected[r]}, MatVecQ4K_Q8K gave {actual[r]}");
    }

    // Dequantizes one Q4_K row and the Q8_K activation (scratch layout of SimdKernels.QuantizeRowToQ8K) to doubles.
    // Returns the dot product and the sum of the absolute terms (the scale the tolerance is taken against).
    private static (double Dot, double SumAbs) ReferenceDot(ReadOnlySpan<byte> row, ReadOnlySpan<byte> scratch, int nb)
    {
        ReadOnlySpan<float> dy = MemoryMarshal.Cast<byte, float>(scratch.Slice(0, nb * 4));
        ReadOnlySpan<sbyte> q8 = MemoryMarshal.Cast<byte, sbyte>(scratch.Slice(nb * 4, nb * 256));
        double dot = 0.0, sumAbs = 0.0;
        for (int b = 0; b < nb; b++)
        {
            ReadOnlySpan<byte> block = row.Slice(b * BlockBytes, BlockBytes);
            double d = ReadHalf(block, 0);
            double dmin = ReadHalf(block, 2);
            ReadOnlySpan<byte> packed = block.Slice(4, 12);
            ReadOnlySpan<byte> qs = block.Slice(16, 128);
            for (int j = 0; j < 8; j++)
            {
                ScaleMinK4(j, packed, out int sc, out int m);
                for (int l = 0; l < 32; l++)
                {
                    byte q = qs[32 * (j / 2) + l];
                    int nibble = (j & 1) == 0 ? q & 0xF : q >> 4;
                    double w = d * sc * nibble - dmin * m;
                    double a = (double)dy[b] * q8[b * 256 + 32 * j + l];
                    dot += w * a;
                    sumAbs += Math.Abs(w * a);
                }
            }
        }
        return (dot, sumAbs);
    }

    // get_scale_min_k4 from ggml-quants.c.
    private static void ScaleMinK4(int j, ReadOnlySpan<byte> q, out int scale, out int min)
    {
        if (j < 4)
        {
            scale = q[j] & 63;
            min = q[j + 4] & 63;
        }
        else
        {
            scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }

    private static double ReadHalf(ReadOnlySpan<byte> buf, int offset) =>
        (double)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(buf.Slice(offset)));

    private static float Uniform(Random rng, float lo, float hi) => lo + rng.NextSingle() * (hi - lo);

    private static float[] RandomInput(int count, Random rng)
    {
        var input = new float[count];
        for (int i = 0; i < input.Length; i++) input[i] = Uniform(rng, -2f, 2f);
        return input;
    }

    private static void WriteHalf(byte[] buf, int offset, Half value) =>
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(offset), BitConverter.HalfToUInt16Bits(value));

    // Block: [d: Half][dmin: Half][scales: 12 bytes][qs: 128 bytes], 144 bytes per 256 values. d and dmin are small positive; the rest is random.
    private static byte[] BuildQ4K(int rows, int cols, Random rng)
    {
        int bytesPerRow = (cols / 256) * BlockBytes;
        var w = new byte[rows * bytesPerRow];
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < cols / 256; b++)
            {
                int off = r * bytesPerRow + b * BlockBytes;
                WriteHalf(w, off, (Half)Uniform(rng, 0.001f, 0.01f));
                WriteHalf(w, off + 2, (Half)Uniform(rng, 0.001f, 0.01f));
                rng.NextBytes(w.AsSpan(off + 4, BlockBytes - 4));
            }
        return w;
    }
}
