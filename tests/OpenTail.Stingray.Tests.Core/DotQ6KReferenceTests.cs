using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="SimdKernels.DotQ6K"/> (the float-input Q6_K dot used by the CPU forward passes) against the weights' own definition.
/// The reference dequantises each 210-byte block exactly as ggml's <c>dequantize_row_q6_K</c> does (ggml-quants.c, examples/audio.cpp/external/ggml):
/// ql in bytes 0..127, qh in 128..191, int8 scales in 192..207, d as fp16 at 208, and the same loop order over the two halves.
/// The float kernel first rounds the activations to Q8_K, so the expected value is the dot with the unrounded activations plus a
/// bound from that rounding: each element moves by at most one Q8_K step, which is amax/127 of its 256-value block.
/// The float kernel runs <c>DotQ6K_Q8K</c> internally, so this test covers that path too, but only to the rounding bound: an error
/// smaller than one Q8_K step per element would pass. The weight decode and the offset correction are the parts pinned tightly.
/// </summary>
public sealed unsafe class DotQ6KReferenceTests
{
    private const int BlockBytes = 210;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(1, 21)]
    [InlineData(2, 22)]
    [InlineData(3, 23)]
    public void DotQ6K_MatchesTheGgmlDequantizedDot(int numBlocks, int seed)
    {
        byte[] row = MakeRow(numBlocks, seed);
        int cols = numBlocks * BlockValues;
        float[] x = MakeInput(cols, seed + 100);

        float[] w = DequantizeRow(row, numBlocks);
        double expected = 0, absSum = 0, rounding = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            float amax = 0;
            for (int i = b * BlockValues; i < (b + 1) * BlockValues; i++) amax = Math.Max(amax, Math.Abs(x[i]));
            for (int i = b * BlockValues; i < (b + 1) * BlockValues; i++)
            {
                double term = (double)w[i] * x[i];
                expected += term;
                absSum += Math.Abs(term);
                rounding += Math.Abs((double)w[i]) * amax / 127.0;
            }
        }

        float got;
        fixed (byte* r = row)
        fixed (float* xp = x)
            got = SimdKernels.DotQ6K(r, xp, cols);

        double tolerance = rounding + 1e-5 * absSum + 1e-5;
        Assert.True(Math.Abs(got - expected) <= tolerance,
            $"DotQ6K {got:G9} vs ggml-dequantized reference {expected:G9} (tolerance {tolerance:G3}, {numBlocks} blocks)");
    }

    /// <summary>ggml's dequantize_row_q6_K, transcribed; the output order is the order the loop writes it.</summary>
    private static float[] DequantizeRow(byte[] row, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(row, off + 208);
            int qlOff = off, qhOff = off + 128, scOff = off + 192;
            for (int n = 0; n < BlockValues; n += 128)
            {
                for (int l = 0; l < 32; ++l)
                {
                    int isc = l / 16;
                    int q1 = ((row[qlOff + l] & 0xF) | (((row[qhOff + l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((row[qlOff + l + 32] & 0xF) | (((row[qhOff + l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((row[qlOff + l] >> 4) | (((row[qhOff + l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((row[qlOff + l + 32] >> 4) | (((row[qhOff + l] >> 6) & 3) << 4)) - 32;
                    float s0 = (sbyte)row[scOff + isc + 0];
                    float s2 = (sbyte)row[scOff + isc + 2];
                    float s4 = (sbyte)row[scOff + isc + 4];
                    float s6 = (sbyte)row[scOff + isc + 6];
                    y[yi + l + 0] = d * s0 * q1;
                    y[yi + l + 32] = d * s2 * q2;
                    y[yi + l + 64] = d * s4 * q3;
                    y[yi + l + 96] = d * s6 * q4;
                }
                yi += 128;
                qlOff += 64;
                qhOff += 32;
                scOff += 8;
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
            WriteHalf(bytes, off + 208, 0.004f + 0.001f * (off / BlockBytes)); // d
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
