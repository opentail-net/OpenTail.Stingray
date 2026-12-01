using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for Q2_K against ggml's <c>dequantize_row_q2_K</c> (ggml-quants.c, examples/audio.cpp/external/ggml),
/// transcribed loop for loop. The reference is the same transcription <c>DotQ2KReferenceTests</c> uses for the dot kernel; this test covers the
/// Dequantize path that loads Q2_K weights, which that test does not reach. Blocks are 84 bytes: 16 scale bytes (low nibble scale, high
/// nibble minimum), 64 bytes of 2-bit quants, then fp16 d and dmin. Products are a small integer times an fp16 value, so the tolerance is
/// one float rounding step per product.
/// </summary>
public sealed class DequantizeQ2KReferenceTests
{
    private const int BlockBytes = 84;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(1, 151)]
    [InlineData(3, 152)]
    public void Q2_K_MatchesTheGgmlDequantizer(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed);
        float[] expected = Reference(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.Q2_K, got.Length);

        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-6f,
                $"Q2_K element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    /// <summary>ggml's dequantize_row_q2_K, transcribed: the output order is the order the loop writes it.</summary>
    private static float[] Reference(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(src, off + 80);
            float min = HalfAt(src, off + 82);
            int isIdx = 0;
            int qOff = off + 16;
            for (int n = 0; n < BlockValues; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; ++j)
                {
                    byte sc = src[off + isIdx++];
                    float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l)
                        y[yi++] = dl * ((sbyte)((src[qOff + l] >> shift) & 3)) - ml;

                    sc = src[off + isIdx++];
                    dl = d * (sc & 0xF);
                    ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l)
                        y[yi++] = dl * ((sbyte)((src[qOff + l + 16] >> shift) & 3)) - ml;

                    shift += 2;
                }
                qOff += 32;
            }
        }
        return y;
    }

    private static byte[] MakeBlocks(int numBlocks, int seed)
    {
        var rng = new Random(seed);
        byte[] bytes = new byte[numBlocks * BlockBytes];
        rng.NextBytes(bytes);
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            WriteHalf(bytes, off + 80, 0.010f + 0.003f * b);
            WriteHalf(bytes, off + 82, 0.020f);
        }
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
