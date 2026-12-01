using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="SimdKernels.DotQ3K"/> (the float-input Q3_K dot used by the CPU forward passes) against the weights' own definition.
/// The reference dequantises each 110-byte block exactly as ggml's <c>dequantize_row_q3_K</c> does (ggml-quants.c, examples/audio.cpp/external/ggml):
/// high-bit mask in bytes 0..31, low 2-bit quants in 32..95, twelve bytes of packed 6-bit scales at 96, and d as fp16 at 108, with the same
/// aux-word unpacking of the scales and the same loop order. The dot uses the unrounded float activations, because this kernel does not
/// quantise them (unlike the Q6_K float path), so the tolerance is float summation only.
/// </summary>
public sealed unsafe class DotQ3KReferenceTests
{
    private const int BlockBytes = 110;
    private const int BlockValues = 256;

    [Theory]
    [InlineData(1, 31)]
    [InlineData(2, 32)]
    [InlineData(3, 33)]
    public void DotQ3K_MatchesTheGgmlDequantizedDot(int numBlocks, int seed)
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
            got = SimdKernels.DotQ3K(r, xp, cols);

        double tolerance = 1e-5 * absSum + 1e-6;
        Assert.True(Math.Abs(got - expected) <= tolerance,
            $"DotQ3K {got:G9} vs ggml-dequantized reference {expected:G9} (tolerance {tolerance:G3}, {numBlocks} blocks)");
    }

    /// <summary>ggml's dequantize_row_q3_K, transcribed; the output order is the order the loop writes it.</summary>
    private static float[] DequantizeRow(byte[] row, int numBlocks)
    {
        const uint kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
        float[] y = new float[numBlocks * BlockValues];
        int yi = 0;
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float dAll = HalfAt(row, off + 108);

            // memcpy(aux, scales, 12), then the four-word unpack, exactly as ggml.
            uint[] aux = new uint[4];
            for (int i = 0; i < 3; i++) aux[i] = ReadU32(row, off + 96 + 4 * i);
            uint tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            sbyte[] scales = new sbyte[16];
            for (int i = 0; i < 4; i++)
                for (int k = 0; k < 4; k++)
                    scales[i * 4 + k] = (sbyte)(byte)(aux[i] >> (8 * k));

            int qOff = off + 32;
            int hmOff = off;
            byte m = 1;
            int isc = 0;
            for (int n = 0; n < BlockValues; n += 128)
            {
                int shift = 0;
                for (int j = 0; j < 4; ++j)
                {
                    float dl = dAll * (scales[isc++] - 32);
                    for (int l = 0; l < 16; ++l)
                        y[yi++] = dl * (((row[qOff + l] >> shift) & 3) - ((row[hmOff + l] & m) != 0 ? 0 : 4));

                    dl = dAll * (scales[isc++] - 32);
                    for (int l = 0; l < 16; ++l)
                        y[yi++] = dl * (((row[qOff + l + 16] >> shift) & 3) - ((row[hmOff + l + 16] & m) != 0 ? 0 : 4));

                    shift += 2;
                    m = (byte)(m << 1);
                }
                qOff += 32;
            }
        }
        return y;
    }

    private static uint ReadU32(byte[] buf, int offset) =>
        (uint)(buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | (buf[offset + 3] << 24));

    private static float HalfAt(byte[] buf, int offset) =>
        (float)BitConverter.UInt16BitsToHalf((ushort)(buf[offset] | (buf[offset + 1] << 8)));

    private static byte[] MakeRow(int numBlocks, int seed)
    {
        var rng = new Random(seed);
        byte[] bytes = new byte[numBlocks * BlockBytes];
        rng.NextBytes(bytes);
        for (int off = 0; off + BlockBytes <= bytes.Length; off += BlockBytes)
            WriteHalf(bytes, off + 108, 0.02f + 0.005f * (off / BlockBytes)); // d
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
