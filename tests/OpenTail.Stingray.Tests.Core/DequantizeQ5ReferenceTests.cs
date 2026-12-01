using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for Q5_0 and Q5_1 against ggml's <c>dequantize_row_q5_0</c> and <c>dequantize_row_q5_1</c>
/// (ggml-quants.c, examples/audio.cpp/external/ggml), transcribed loop for loop. Q5_0 blocks are 22 bytes: fp16 d, a 32-bit qh of fifth bits,
/// and 16 bytes of nibbles. Q5_1 blocks are 24 bytes: fp16 d, fp16 m, qh, and nibbles; each value adds m. Each value is a 5-bit integer
/// (nibble plus a fifth bit from qh) times d, which is exact in float; Q5_1 adds m, so the tolerance allows for one float addition.
/// </summary>
public sealed class DequantizeQ5ReferenceTests
{
    private const int Q5_0BlockBytes = 22;
    private const int Q5_1BlockBytes = 24;
    private const int BlockValues = 32;

    [Theory]
    [InlineData(1, 121)]
    [InlineData(3, 122)]
    public void Q5_0_MatchesTheGgmlDequantizer(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed, withMin: false);
        float[] expected = ReferenceQ5_0(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.Q5_0, got.Length);
        AssertClose(expected, got, "Q5_0");
    }

    [Theory]
    [InlineData(1, 131)]
    [InlineData(3, 132)]
    public void Q5_1_MatchesTheGgmlDequantizer(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed, withMin: true);
        float[] expected = ReferenceQ5_1(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.Q5_1, got.Length);
        AssertClose(expected, got, "Q5_1");
    }

    /// <summary>ggml's dequantize_row_q5_0, transcribed: x = (nibble, with the fifth bit moved to bit 4) minus 16, and y = x times d.</summary>
    private static float[] ReferenceQ5_0(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        for (int i = 0; i < numBlocks; i++)
        {
            int off = i * Q5_0BlockBytes;
            float d = HalfAt(src, off);
            uint qh = ReadU32(src, off + 2);
            for (int j = 0; j < BlockValues / 2; j++)
            {
                int xh0 = (int)(((qh >> (j + 0)) << 4) & 0x10);
                int xh1 = (int)(((qh >> (j + 12))) & 0x10);
                int x0 = ((src[off + 6 + j] & 0x0F) | xh0) - 16;
                int x1 = ((src[off + 6 + j] >> 4) | xh1) - 16;
                y[i * BlockValues + j + 0] = x0 * d;
                y[i * BlockValues + j + BlockValues / 2] = x1 * d;
            }
        }
        return y;
    }

    /// <summary>ggml's dequantize_row_q5_1, transcribed: x = nibble with the fifth bit moved to bit 4, and y = x times d plus m.</summary>
    private static float[] ReferenceQ5_1(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        for (int i = 0; i < numBlocks; i++)
        {
            int off = i * Q5_1BlockBytes;
            float d = HalfAt(src, off);
            float m = HalfAt(src, off + 2);
            uint qh = ReadU32(src, off + 4);
            for (int j = 0; j < BlockValues / 2; j++)
            {
                int xh0 = (int)(((qh >> (j + 0)) << 4) & 0x10);
                int xh1 = (int)(((qh >> (j + 12))) & 0x10);
                int x0 = (src[off + 8 + j] & 0x0F) | xh0;
                int x1 = (src[off + 8 + j] >> 4) | xh1;
                y[i * BlockValues + j + 0] = x0 * d + m;
                y[i * BlockValues + j + BlockValues / 2] = x1 * d + m;
            }
        }
        return y;
    }

    private static void AssertClose(float[] expected, float[] got, string dtype)
    {
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-6f,
                $"{dtype} element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    private static byte[] MakeBlocks(int numBlocks, int seed, bool withMin)
    {
        var rng = new Random(seed);
        int stride = withMin ? Q5_1BlockBytes : Q5_0BlockBytes;
        byte[] bytes = new byte[numBlocks * stride];
        rng.NextBytes(bytes);
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * stride;
            WriteHalf(bytes, off, (b % 2 == 0 ? 1 : -1) * (0.02f + 0.01f * b));
            if (withMin)
                WriteHalf(bytes, off + 2, (float)(rng.NextDouble() - 0.5));
        }
        return bytes;
    }

    private static uint ReadU32(byte[] buf, int offset) =>
        (uint)(buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | (buf[offset + 3] << 24));

    private static float HalfAt(byte[] buf, int offset) =>
        (float)BitConverter.UInt16BitsToHalf((ushort)(buf[offset] | (buf[offset + 1] << 8)));

    private static void WriteHalf(byte[] buffer, int offset, float value)
    {
        ushort bits = BitConverter.HalfToUInt16Bits((Half)value);
        buffer[offset] = (byte)(bits & 0xFF);
        buffer[offset + 1] = (byte)(bits >> 8);
    }
}
