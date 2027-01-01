using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="SimdKernels.DotQ8_0"/> (the float-input Q8_0 dot) against the weights' own definition. ggml's <c>dequantize_row_q8_0</c>
/// (ggml-quants.c, examples/audio.cpp/external/ggml) gives each value as <c>qs[j] * d</c>, where d is an fp16 scale at byte 0 of each
/// 34-byte block and qs is 32 int8 quants at bytes 2..33. This kernel takes the float activations directly (it does not quantise them),
/// so the dot is compared with the exact dequantised dot and the tolerance is float summation only. Other default-run tests use this kernel
/// as an oracle for other formats; this test checks the oracle itself. On this host <c>DotQ8_0</c> takes its FMA path; the scalar fallback
/// is not exercised here.
/// </summary>
public sealed unsafe class DotQ8_0ReferenceTests
{
    private const int BlockBytes = 34;
    private const int BlockValues = 32;

    [Theory]
    [InlineData(1, 61)]
    [InlineData(2, 62)]
    [InlineData(5, 63)]
    public void DotQ8_0_MatchesTheGgmlDequantizedDot(int numBlocks, int seed)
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
            got = SimdKernels.DotQ8_0(r, xp, cols);

        double tolerance = 1e-5 * absSum + 1e-6;
        Assert.True(Math.Abs(got - expected) <= tolerance,
            $"DotQ8_0 {got:G9} vs ggml-dequantized reference {expected:G9} (tolerance {tolerance:G3}, {numBlocks} blocks)");
    }

    /// <summary>A few inputs at once give the bits of each alone, whichever way they are paired up.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void MatMulFloatInputs_GivesTheDotOfEachInputAlone(int inputs)
    {
        const int Blocks = 5, Cols = Blocks * BlockValues, Rows = 70;
        byte[] weights = [.. Enumerable.Range(0, Rows).SelectMany(r => MakeRow(Blocks, 200 + r))];
        float[] x = MakeInput(inputs * Cols, 7), actual = new float[inputs * Rows];
        fixed (byte* w = weights)
        fixed (float* xp = x, y = actual)
        {
            SimdKernels.MatMulFloatInputs(y, w, xp, inputs, Rows, Cols, DType.Q8_0);
            for (int i = 0; i < inputs; i++)
                for (int r = 0; r < Rows; r++) Assert.Equal(SimdKernels.DotQ8_0(w + r * Blocks * BlockBytes, xp + i * Cols, Cols), actual[i * Rows + r]);
        }
    }

    /// <summary>ggml's dequantize_row_q8_0, transcribed: y = qs[j] * d.</summary>
    private static float[] DequantizeRow(byte[] row, int numBlocks)
    {
        float[] y = new float[numBlocks * BlockValues];
        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * BlockBytes;
            float d = HalfAt(row, off);
            for (int j = 0; j < BlockValues; j++)
                y[b * BlockValues + j] = (sbyte)row[off + 2 + j] * d;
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
            WriteHalf(bytes, off, 0.02f + 0.005f * (off / BlockBytes)); // d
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
