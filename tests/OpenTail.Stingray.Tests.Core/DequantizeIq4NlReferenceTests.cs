using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for IQ4_NL against ggml's <c>dequantize_row_iq4_nl</c> (ggml-quants.c, examples/audio.cpp/external/ggml),
/// transcribed loop for loop. Blocks are 18 bytes: fp16 d, then 16 bytes of nibbles; the low nibble of byte j gives value j, the high nibble
/// gives value j + 16, and each value is d times an entry of ggml's 16-entry non-linear codebook <c>kvalues_iq4nl</c>. The codebook is written
/// here as literals from ggml-common.h, not read from <see cref="IqCodebooks"/>, so the test does not depend on the table it checks.
/// Each product is an 8-bit integer times an fp16 value, which is exact in float.
/// </summary>
public sealed class DequantizeIq4NlReferenceTests
{
    private const int BlockBytes = 18;
    private const int BlockValues = 32;

    /// <summary>ggml-common.h: kvalues_iq4nl[16].</summary>
    private static readonly int[] KValuesIq4Nl =
    {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    };

    [Theory]
    [InlineData(1, 141)]
    [InlineData(3, 142)]
    public void IQ4_NL_MatchesTheGgmlDequantizer(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed);
        float[] expected = Reference(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.IQ4_NL, got.Length);

        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-6f,
                $"IQ4_NL element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    /// <summary>ggml's dequantize_row_iq4_nl, transcribed.</summary>
    private static float[] Reference(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        for (int i = 0; i < numBlocks; i++)
        {
            int off = i * BlockBytes;
            float d = HalfAt(src, off);
            for (int j = 0; j < BlockValues / 2; j++)
            {
                y[i * BlockValues + j] = d * KValuesIq4Nl[src[off + 2 + j] & 0xf];
                y[i * BlockValues + j + BlockValues / 2] = d * KValuesIq4Nl[src[off + 2 + j] >> 4];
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
            WriteHalf(bytes, b * BlockBytes, (b % 2 == 0 ? 1 : -1) * (0.01f + 0.005f * b));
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
