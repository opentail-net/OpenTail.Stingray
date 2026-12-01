using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for the two ternary dtypes against ggml's dequantisers (ggml-quants.c, examples/audio.cpp/external/ggml),
/// transcribed loop for loop with the same output order. TQ2_0: 66-byte blocks, 64 bytes of 2-bit quants then an fp16 d; each value is
/// (q - 1) * d. TQ1_0: 54-byte blocks, 48 bytes of base-3 packed quants, 4 bytes of base-3 packed quants (qh), then an fp16 d; each value is
/// (xi - 1) * d, where xi comes from ggml's multiply-and-shift digit extraction. Both products are a small integer times an fp16 value, which
/// is exact in float, so the comparison is exact (zero may be either sign).
/// </summary>
public sealed class DequantizeTernaryReferenceTests
{
    private const int Tq2BlockBytes = 66;
    private const int Tq1BlockBytes = 54;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(1, 81)]
    [InlineData(3, 82)]
    public void TQ2_0_DecodesAsTwoBitMinusOneTimesD(int numBlocks, int seed)
    {
        byte[] src = MakeTq2(numBlocks, seed);
        float[] expected = ReferenceTq2(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.TQ2_0, got.Length);
        AssertExact(expected, got, "TQ2_0");
    }

    [Theory]
    [InlineData(1, 91)]
    [InlineData(2, 92)]
    public void TQ1_0_DecodesBase3DigitsTimesD(int numBlocks, int seed)
    {
        byte[] src = MakeTq1(numBlocks, seed);
        float[] expected = ReferenceTq1(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.TQ1_0, got.Length);
        AssertExact(expected, got, "TQ1_0");
    }

    /// <summary>ggml's dequantize_row_tq2_0, transcribed: 2 chunks of 32 bytes, 4 shifts, 32 lanes.</summary>
    private static float[] ReferenceTq2(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * Tq2BlockBytes;
            float d = HalfAt(src, off + 64);
            for (int j = 0; j < 64; j += 32)
                for (int l = 0; l < 4; l++)
                    for (int m = 0; m < 32; m++)
                    {
                        int q = (src[off + j + m] >> (l * 2)) & 3;
                        y[yi++] = (q - 1) * d;
                    }
        }
        return y;
    }

    /// <summary>ggml's dequantize_row_tq1_0, transcribed. A uint8 product wraps mod 256, as in C.</summary>
    private static float[] ReferenceTq1(byte[] src, int numBlocks)
    {
        int[] pow3 = { 1, 3, 9, 27, 81, 243 };
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * Tq1BlockBytes;
            float d = HalfAt(src, off + 52);

            // qs[48]: one 32-byte chunk (5 groups of 32), then a 16-byte chunk (5 groups of 16).
            for (int n = 0; n < 5; n++)
                for (int m = 0; m < 32; m++)
                {
                    byte q = unchecked((byte)(src[off + m] * pow3[n]));
                    int xi = ((ushort)q * 3) >> 8;
                    y[yi++] = (xi - 1) * d;
                }
            for (int n = 0; n < 5; n++)
                for (int m = 0; m < 16; m++)
                {
                    byte q = unchecked((byte)(src[off + 32 + m] * pow3[n]));
                    int xi = ((ushort)q * 3) >> 8;
                    y[yi++] = (xi - 1) * d;
                }

            // qh[4]: 4 groups of 4.
            for (int n = 0; n < 4; n++)
                for (int j = 0; j < 4; j++)
                {
                    byte q = unchecked((byte)(src[off + 48 + j] * pow3[n]));
                    int xi = ((ushort)q * 3) >> 8;
                    y[yi++] = (xi - 1) * d;
                }
        }
        return y;
    }

    private static void AssertExact(float[] expected, float[] got, string dtype)
    {
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(got[i] == expected[i],
                $"{dtype} element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    private static byte[] MakeTq2(int numBlocks, int seed)
    {
        var rng = new Random(seed);
        byte[] bytes = new byte[numBlocks * Tq2BlockBytes];
        rng.NextBytes(bytes);
        for (int b = 0; b < numBlocks; b++)
            WriteHalf(bytes, b * Tq2BlockBytes + 64, (b % 2 == 0 ? 1 : -1) * (0.03f + 0.01f * b));
        return bytes;
    }

    private static byte[] MakeTq1(int numBlocks, int seed)
    {
        var rng = new Random(seed);
        byte[] bytes = new byte[numBlocks * Tq1BlockBytes];
        rng.NextBytes(bytes);
        for (int b = 0; b < numBlocks; b++)
            WriteHalf(bytes, b * Tq1BlockBytes + 52, (b % 2 == 0 ? 1 : -1) * (0.02f + 0.01f * b));
        return bytes;
    }

    private static float HalfAt(byte[] buf, int offset) =>
        (float)BitConverter.UInt16BitsToHalf((ushort)(buf[offset] | (buf[offset + 1] << 8)));

    private static void WriteHalf(byte[] buffer, int offset, float value)
    {
        ushort bits = BitConverter.HalfToUInt16Bits((Half)value);
        buffer[offset] = (byte)(bits & 0xFF);
        buffer[offset + 1] = (byte)(bits >> 8);
    }
}
