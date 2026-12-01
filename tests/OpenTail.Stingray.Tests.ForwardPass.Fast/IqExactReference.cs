using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Shared by the IQ4_XS accuracy tests: a random weight matrix in the IQ4_XS block layout (136 bytes per 256 values), and an exact
/// reference dot product in double precision (the scalar block algebra with every product and the sum in double).
/// </summary>
internal static unsafe class IqExactReference
{
    public const int BytesPerBlock = 136;

    private static readonly sbyte[] Codebook = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

    public static byte[] BuildMatrix(int rows, int cols, Random rng)
    {
        int blocksPerRow = cols / 256;
        int bytesPerRow = blocksPerRow * BytesPerBlock;
        var bytes = new byte[rows * bytesPerRow];
        for (int r = 0; r < rows; r++)
        for (int b = 0; b < blocksPerRow; b++)
        {
            int off = r * bytesPerRow + b * BytesPerBlock;
            for (int i = 2; i < BytesPerBlock; i++)
                bytes[off + i] = (byte)rng.Next(256);
            float d = (float)(rng.NextDouble() * 0.09 + 0.01);
            ushort dHalf = BitConverter.HalfToUInt16Bits((Half)d);
            bytes[off] = (byte)(dHalf & 0xFF);
            bytes[off + 1] = (byte)(dHalf >> 8);
        }
        return bytes;
    }

    public static double Exact(byte* row, byte* scratch, int cols)
    {
        int nb = cols / 256;
        float* dArr = (float*)scratch;
        sbyte* qsArr = (sbyte*)(scratch + nb * 4);
        double sum = 0;
        for (int ibl = 0; ibl < nb; ibl++)
        {
            byte* blk = row + ibl * BytesPerBlock;
            double d4d8 = (double)HalfConv.ToFloat(blk) * dArr[ibl];
            int h = blk[2] | (blk[3] << 8);
            byte* scalesL = blk + 4;
            byte* qs = blk + 8;
            sbyte* q8 = qsArr + ibl * 256;
            int qOff = 0;
            for (int ib = 0; ib < 8; ib += 2)
            {
                int ls1 = (scalesL[ib / 2] & 0xF) | ((h << 4) & 0x30);
                int ls2 = (scalesL[ib / 2] >> 4) | ((h << 2) & 0x30);
                h >>= 4;
                long s1 = 0, s2 = 0;
                for (int j = 0; j < 16; j++)
                {
                    s1 += q8[qOff + j] * Codebook[qs[j] & 0xF];
                    s2 += q8[qOff + 16 + j] * Codebook[qs[j] >> 4];
                }
                sum += d4d8 * (ls1 - 32) * (s1 + s2);
                qs += 16; qOff += 32;
                s1 = 0; s2 = 0;
                for (int j = 0; j < 16; j++)
                {
                    s1 += q8[qOff + j] * Codebook[qs[j] & 0xF];
                    s2 += q8[qOff + 16 + j] * Codebook[qs[j] >> 4];
                }
                sum += d4d8 * (ls2 - 32) * (s1 + s2);
                qs += 16; qOff += 32;
            }
        }
        return sum;
    }
}
