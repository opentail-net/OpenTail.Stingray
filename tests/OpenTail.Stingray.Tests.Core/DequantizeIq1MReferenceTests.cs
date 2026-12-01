using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// IQ1_M dequantisation against ggml's <c>dequantize_row_iq1_m</c> (ggml-quants.c, examples/audio.cpp/external/ggml), transcribed loop for loop.
/// Blocks are 56 bytes: 32 bytes of grid indices (qs), 16 bytes of high index bits and sign selectors (qh), and 8 bytes of scale words.
/// The fp16 super-scale d is not stored in one place: its four nibbles are the top nibbles of the four little-endian scale words, and the low
/// 12 bits of each word hold the 3-bit sub-block scales. The test builds each block from a chosen, valid fp16 d and random scale bits, so
/// the packing is exercised without producing NaN or infinity. The grid is <see cref="IqCodebooks.Iq1sGrid"/> (ggml's iq1s_grid, pinned by the
/// hash in <c>DequantizeIq1SReferenceTests</c>).
/// </summary>
public sealed class DequantizeIq1MReferenceTests
{
    private const int BlockBytes = 56;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(2, 111)]
    [InlineData(3, 112)]
    public void IQ1_M_MatchesTheGgmlDequantizer(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed);
        float[] expected = Reference(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.IQ1_M, got.Length);

        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-6f,
                $"IQ1_M element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    /// <summary>ggml's dequantize_row_iq1_m, transcribed. The delta is ggml's IQ1M_DELTA = IQ1S_DELTA = 0.125.</summary>
    private static float[] Reference(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            int[] sc = new int[4];
            for (int k = 0; k < 4; k++)
                sc[k] = src[off + 48 + 2 * k] | (src[off + 48 + 2 * k + 1] << 8);

            int packed = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            float d = (float)BitConverter.UInt16BitsToHalf((ushort)packed);

            int qsOff = off, qhOff = off + 32;
            for (int ib = 0; ib < 8; ib++)
            {
                float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
                float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);

                int qh0 = src[qhOff], qh1 = src[qhOff + 1];
                int[] idx =
                {
                    src[qsOff] | ((qh0 << 8) & 0x700),
                    src[qsOff + 1] | ((qh0 << 4) & 0x700),
                    src[qsOff + 2] | ((qh1 << 8) & 0x700),
                    src[qsOff + 3] | ((qh1 << 4) & 0x700),
                };
                float[] delta =
                {
                    (qh0 & 0x08) != 0 ? -0.125f : 0.125f,
                    (qh0 & 0x80) != 0 ? -0.125f : 0.125f,
                    (qh1 & 0x08) != 0 ? -0.125f : 0.125f,
                    (qh1 & 0x80) != 0 ? -0.125f : 0.125f,
                };

                for (int l = 0; l < 4; l++)
                {
                    float dl = l < 2 ? dl1 : dl2;
                    ulong g = IqCodebooks.Iq1sGrid[idx[l]];
                    for (int j = 0; j < 8; j++)
                    {
                        sbyte gv = (sbyte)(byte)(g >> (8 * j));
                        y[yi++] = dl * (gv + delta[l]);
                    }
                }

                qsOff += 4;
                qhOff += 2;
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
            float d = (b % 2 == 0 ? 1 : -1) * (0.03f + 0.01f * b);
            ushort dBits = BitConverter.HalfToUInt16Bits((Half)d);
            for (int k = 0; k < 4; k++)
            {
                // Keep the random low 12 bits (sub-block scales); the top nibble carries d's nibble k.
                int low = (bytes[off + 48 + 2 * k] | (bytes[off + 48 + 2 * k + 1] << 8)) & 0x0FFF;
                int word = low | (((dBits >> (4 * k)) & 0xF) << 12);
                bytes[off + 48 + 2 * k] = (byte)(word & 0xFF);
                bytes[off + 48 + 2 * k + 1] = (byte)(word >> 8);
            }
        }
        return bytes;
    }
}
