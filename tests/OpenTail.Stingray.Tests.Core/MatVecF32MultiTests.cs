using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// <see cref="SimdKernels.MatVecF32Multi"/> (tokens blocked against each row chunk; the Qwen4 prefill router) must give
/// exactly what <see cref="SimdKernels.MatVecF32(float*, float*, float*, int, int)"/> gives per token, including rows that
/// fall to the single-row tail of a chunk.
/// </summary>
public sealed unsafe class MatVecF32MultiTests
{
    [Theory]
    [InlineData(256, 2048, 37)]
    [InlineData(70, 256, 5)]
    [InlineData(301, 64, 20)]
    [InlineData(16, 64, 3)]
    public void Multi_MatchesPerTokenMatVecBitForBit(int rows, int cols, int tokens)
    {
        var rng = new Random(rows * 31 + cols + tokens);
        var w = new float[rows * cols];
        var x = new float[tokens * cols];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var expected = new float[tokens * rows];
        var actual = new float[tokens * rows];
        fixed (float* pw = w, px = x, pe = expected, pa = actual)
        {
            for (int t = 0; t < tokens; t++)
                SimdKernels.MatVecF32(pe + (long)t * rows, pw, px + (long)t * cols, rows, cols);
            SimdKernels.MatVecF32Multi(pa, pw, px, tokens, rows, cols);
        }
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"rows={rows} cols={cols}: token {i / rows} row {i % rows}: {expected[i]} vs {actual[i]}");
    }
}
