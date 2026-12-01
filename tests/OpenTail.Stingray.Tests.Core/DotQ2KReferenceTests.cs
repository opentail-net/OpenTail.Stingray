using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="SimdKernels.DotQ2K"/> (the float-input Q2_K dot used by the CPU forward passes) against the weights' own definition.
/// The reference dequantises each block exactly as ggml's <c>dequantize_row_q2_K</c> does (ggml-quants.c, examples/audio.cpp/external/ggml):
/// 84-byte blocks, scales in bytes 0..15 (low nibble scale, high nibble min), quants in bytes 16..79, d and dmin as fp16 at 80 and 82,
/// and the same loop order over the two 128-value halves, four shifts and two 16-value sub-blocks. The dot is then taken in double precision.
/// The Q8_K variants (<c>DotQ2K_Q8K</c>) are pinned to ggml's generic formula by <c>SimdKernelsQ2KQ3KGgmlFormulaTests</c> (ForwardPass.Fast);
/// the float-input <c>DotQ2K</c> had no check against the weights' definition, and this test is that check.
/// On this FMA-capable host <c>DotQ2K</c> runs the AVX2 kernel; the scalar fallback is private and runs only without FMA.
/// </summary>
public sealed unsafe class DotQ2KReferenceTests
{
    private const int BlockBytes = 84;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(1, 11)]
    [InlineData(2, 12)]
    [InlineData(3, 13)]
    public void DotQ2K_MatchesTheGgmlDequantizedDot(int numBlocks, int seed)
    {
        byte[] row = MakeRow(numBlocks, seed);
        int cols = numBlocks * BlockValues;
        float[] x = MakeInput(cols, seed + 100);

        float[] dequant = DequantizeRow(row, numBlocks);
        double expected = 0, absSum = 0;
        for (int i = 0; i < cols; i++)
        {
            expected += (double)dequant[i] * x[i];
            absSum += Math.Abs((double)dequant[i] * x[i]);
        }

        float got;
        fixed (byte* r = row)
        fixed (float* xp = x)
            got = SimdKernels.DotQ2K(r, xp, cols);

        // Float accumulation error is bounded by a small multiple of eps times the sum of the magnitudes.
        double tolerance = 1e-5 * absSum + 1e-6;
        Assert.True(Math.Abs(got - expected) <= tolerance,
            $"DotQ2K {got:G9} vs ggml-dequantized reference {expected:G9} (tolerance {tolerance:G3}, {numBlocks} blocks)");
    }

    /// <summary>ggml's dequantize_row_q2_K, transcribed: the output order is the order the loop writes it.</summary>
    private static float[] DequantizeRow(byte[] row, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(row, off + 80);
            float min = HalfAt(row, off + 82);
            int is_ = 0;
            int qOff = off + 16;
            for (int n = 0; n < BlockValues; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; ++j)
                {
                    byte sc = row[off + is_++];
                    float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l)
                        y[yi++] = dl * ((sbyte)((row[qOff + l] >> shift) & 3)) - ml;

                    sc = row[off + is_++];
                    dl = d * (sc & 0xF); ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l)
                        y[yi++] = dl * ((sbyte)((row[qOff + l + 16] >> shift) & 3)) - ml;

                    shift += 2;
                }
                qOff += 32;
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
            WriteHalf(bytes, off + 80, 0.010f + 0.003f * (off / BlockBytes)); // d
            WriteHalf(bytes, off + 82, 0.020f);                               // dmin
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
