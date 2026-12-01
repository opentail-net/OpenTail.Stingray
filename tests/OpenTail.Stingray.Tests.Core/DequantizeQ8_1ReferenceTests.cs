using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="Dequantize.ToFloat32"/> for <see cref="DType.Q8_1"/> against the block definition in ggml's <c>block_q8_1</c>
/// (ggml-common.h, examples/audio.cpp/external/ggml): a 36-byte block with d as fp16 at 0, s as fp16 at 2, and 32 int8 quants at 4..35.
/// The struct comment defines s as d * sum(qs), a sum used by dot products, not a scale, so the dequantised value is qs[j] * d and s
/// must not change the output. ggml's <c>dequantize_row_q8_1</c> declaration is commented out in this checkout and has no implementation,
/// so the reference is the struct definition itself. The existing <c>DequantizeMxfp4Tests.ToFloat32_DecodesQ8_1AndIq4Nl</c> checks one
/// element of one block; this test checks every element, several blocks (which pins the 36-byte stride), and the independence from s.
/// </summary>
public sealed class DequantizeQ8_1ReferenceTests
{
    private const int BlockBytes = 36;
    private const int BlockValues = 32;

    [Theory]
    [InlineData(1, 71)]
    [InlineData(3, 72)]
    public void Q8_1_DecodesEveryElementAsQuantTimesD(int numBlocks, int seed)
    {
        byte[] src = MakeBlocks(numBlocks, seed, sumField: true);
        float[] expected = Reference(src, numBlocks);

        float[] got = new float[numBlocks * BlockValues];
        Dequantize.ToFloat32(src, got, DType.Q8_1, got.Length);

        for (int i = 0; i < expected.Length; i++)
            Assert.True(got[i] == expected[i],
                $"Q8_1 element {i} (block {i / BlockValues}, lane {i % BlockValues}): got {got[i]:G9}, expected {expected[i]:G9}");
    }

    [Fact]
    public void Q8_1_OutputDoesNotDependOnTheSumField()
    {
        byte[] withSum = MakeBlocks(2, 73, sumField: true);
        byte[] zeroSum = (byte[])withSum.Clone();
        for (int b = 0; b < 2; b++)
        {
            zeroSum[b * BlockBytes + 2] = 0;
            zeroSum[b * BlockBytes + 3] = 0;
        }

        float[] a = new float[2 * BlockValues];
        float[] c = new float[2 * BlockValues];
        Dequantize.ToFloat32(withSum, a, DType.Q8_1, a.Length);
        Dequantize.ToFloat32(zeroSum, c, DType.Q8_1, c.Length);

        for (int i = 0; i < a.Length; i++)
            Assert.True(a[i] == c[i], $"Q8_1 element {i} changed when the s field changed: {a[i]:G9} vs {c[i]:G9}");
    }

    /// <summary>qs[j] * d for every block, computed from the block definition.</summary>
    private static float[] Reference(byte[] src, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(src, off);
            for (int j = 0; j < BlockValues; j++)
                y[b * BlockValues + j] = (float)(sbyte)src[off + 4 + j] * d;
        }
        return y;
    }

    /// <summary>Random blocks. When sumField is set, s is written as fp16(d * sum(qs)), the value the struct comment defines.</summary>
    private static byte[] MakeBlocks(int numBlocks, int seed, bool sumField)
    {
        var rng = new Random(seed);
        byte[] bytes = new byte[numBlocks * BlockBytes];
        rng.NextBytes(bytes);
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = 0.01f + 0.004f * b;
            WriteHalf(bytes, off, d);
            if (sumField)
            {
                int sum = 0;
                for (int j = 0; j < BlockValues; j++) sum += (sbyte)bytes[off + 4 + j];
                WriteHalf(bytes, off + 2, (float)(d * sum));
            }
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
