using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="SimdKernels.DotQ5K"/> (the float-input Q5_K dot) against the weights' own definition. The reference dequantises each
/// 176-byte block exactly as ggml's <c>dequantize_row_q5_K</c> does (ggml-quants.c, examples/audio.cpp/external/ggml): d and dmin as fp16
/// at 0 and 2, twelve bytes of packed 6-bit scales and minimums at 4 (<c>get_scale_min_k4</c>), 32 high-bit bytes at 16, and 128 low-quant
/// bytes at 48. The fifth bit of each value comes from the high-bit byte, selected by a mask that moves two bits per sub-block. The
/// activations are not quantised by this kernel, so the tolerance is float summation only.
/// </summary>
public sealed unsafe class DotQ5KReferenceTests
{
    private const int BlockBytes = 176;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(1, 51)]
    [InlineData(2, 52)]
    [InlineData(3, 53)]
    public void DotQ5K_MatchesTheGgmlDequantizedDot(int numBlocks, int seed)
    {
        byte[] row = MakeRow(numBlocks, seed);
        int cols = numBlocks * BlockValues;
        float[] x = MakeInput(cols, seed + 100);

        float[] w = DequantizeRow(row, numBlocks);
        double expected = 0, absSum = 0;
        for (int i = 0; i < cols; i++)
        {
            double term = (double)w[i] * x[i];
            expected += term;
            absSum += Math.Abs(term);
        }

        float got;
        fixed (byte* r = row)
        fixed (float* xp = x)
            got = SimdKernels.DotQ5K(r, xp, cols);

        double tolerance = 1e-5 * absSum + 1e-6;
        Assert.True(Math.Abs(got - expected) <= tolerance,
            $"DotQ5K {got:G9} vs ggml-dequantized reference {expected:G9} (tolerance {tolerance:G3}, {numBlocks} blocks)");
    }

    /// <summary>ggml's get_scale_min_k4, transcribed.</summary>
    private static void ScaleMinK4(byte[] row, int scOff, int j, out int sc, out int m)
    {
        if (j < 4)
        {
            sc = row[scOff + j] & 63;
            m = row[scOff + j + 4] & 63;
        }
        else
        {
            sc = (row[scOff + j + 4] & 0xF) | ((row[scOff + j - 4] >> 6) << 4);
            m = (row[scOff + j + 4] >> 4) | ((row[scOff + j] >> 6) << 4);
        }
    }

    /// <summary>ggml's dequantize_row_q5_K, transcribed; the output order is the order the loop writes it.</summary>
    private static float[] DequantizeRow(byte[] row, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(row, off);
            float min = HalfAt(row, off + 2);
            int qlOff = off + 48;
            int qhOff = off + 16;
            int is_ = 0;
            int u1 = 1, u2 = 2;
            for (int j = 0; j < BlockValues; j += 64)
            {
                ScaleMinK4(row, off + 4, is_ + 0, out int sc, out int m);
                float d1 = d * sc, m1 = min * m;
                ScaleMinK4(row, off + 4, is_ + 1, out sc, out m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l)
                    y[yi++] = d1 * ((row[qlOff + l] & 0xF) + ((row[qhOff + l] & u1) != 0 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l)
                    y[yi++] = d2 * ((row[qlOff + l] >> 4) + ((row[qhOff + l] & u2) != 0 ? 16 : 0)) - m2;
                qlOff += 32;
                is_ += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        return y;
    }

    private static float HalfAt(byte[] buf, int offset) =>
        (float)BitConverter.UInt16BitsToHalf((ushort)(buf[offset] | (buf[offset + 1] << 8)));

    private static byte[] MakeRow(int numBlocks, int seed)
    {
        var rng = new Random(seed);
        byte[] bytes = new byte[numBlocks * BlockBytes];
        rng.NextBytes(bytes);
        for (int off = 0; off + BlockBytes <= bytes.Length; off += BlockBytes)
        {
            WriteHalf(bytes, off, 0.012f + 0.003f * (off / BlockBytes));     // d
            WriteHalf(bytes, off + 2, 0.008f);                               // dmin
        }
        return bytes;
    }

    private static float[] MakeInput(int cols, int seed)
    {
        var rng = new Random(seed);
        float[] x = new float[cols];
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    private static void WriteHalf(byte[] buffer, int offset, float value)
    {
        ushort bits = BitConverter.HalfToUInt16Bits((Half)value);
        buffer[offset] = (byte)(bits & 0xFF);
        buffer[offset + 1] = (byte)(bits >> 8);
    }
}
