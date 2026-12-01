using System.Buffers.Binary;
using System.Security.Cryptography;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// IQ1_S dequantisation against ggml's <c>dequantize_row_iq1_s</c> (ggml-quants.c, examples/audio.cpp/external/ggml), transcribed loop for loop.
/// The grid it indexes is ggml's <c>iq1s_grid</c> (ggml-common.h, 2048 uint64 values). ggml's header is not present on every machine, and a test
/// must not read it, so the grid is pinned by a recorded hash: the little-endian SHA-256 of the 2048 values, computed from the header at this
/// checkout. The decode test then reads the grid from <see cref="IqCodebooks.Iq1sGrid"/>, which the hash test ties to that table.
/// </summary>
public sealed class DequantizeIq1SReferenceTests
{
    private const int BlockBytes = 50;
    private const int BlockValues = 256;
    private const string RecordedGridSha256 = "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a";

    [Fact]
    public void Iq1sGrid_MatchesGgmlTableByRecordedHash()
    {
        ulong[] grid = IqCodebooks.Iq1sGrid;
        Assert.Equal(2048, grid.Length);

        byte[] blob = new byte[grid.Length * 8];
        for (int i = 0; i < grid.Length; i++)
            BinaryPrimitives.WriteUInt64LittleEndian(blob.AsSpan(8 * i, 8), grid[i]);

        string hash = Convert.ToHexString(SHA256.HashData(blob)).ToLowerInvariant();
        Assert.Equal(RecordedGridSha256, hash);
    }

    [Theory]
    [InlineData(2, 101)]
    [InlineData(3, 102)]
    public void IQ1_S_MatchesTheGgmlDequantizer(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed);
        float[] expected = Reference(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.IQ1_S, got.Length);

        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-6f,
                $"IQ1_S element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    /// <summary>ggml's dequantize_row_iq1_s, transcribed. The delta is ggml's IQ1S_DELTA = 0.125.</summary>
    private static float[] Reference(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(src, off);
            int qsOff = off + 2;
            for (int ib = 0; ib < 8; ib++)
            {
                int qh = src[off + 34 + 2 * ib] | (src[off + 34 + 2 * ib + 1] << 8);
                float dl = d * (2 * ((qh >> 12) & 7) + 1);
                float delta = (qh & 0x8000) != 0 ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++)
                {
                    int gi = src[qsOff + l] | (((qh >> (3 * l)) & 7) << 8);
                    ulong g = IqCodebooks.Iq1sGrid[gi];
                    for (int j = 0; j < 8; j++)
                    {
                        sbyte gv = (sbyte)(byte)(g >> (8 * j));
                        y[yi++] = dl * (gv + delta);
                    }
                }
                qsOff += 4;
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
            WriteHalf(bytes, b * BlockBytes, (b % 2 == 0 ? 1 : -1) * (0.04f + 0.01f * b));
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
