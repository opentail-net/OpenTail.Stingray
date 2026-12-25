using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public class Q8_0WeightQuantizerTests
{
    /// <summary>The format written out: the largest value of 32 over 127 as a half, then each value over that scale, rounded to the even neighbour.</summary>
    [Theory]
    [InlineData(1, 32)]
    [InlineData(37, 96)] // the last part of the rows is a short one
    public void WritesEachBlockOfARowInItsPlace(int rows, int cols)
    {
        var random = new Random(5);
        float[] source = [.. Enumerable.Range(0, rows * cols).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        Array.Clear(source, 0, 32); // a block of zeros has a scale of zero

        byte[] blocks = Q8_0WeightQuantizer.Quantize(source, rows, cols);

        Assert.Equal(rows * cols / 32 * 34, blocks.Length);
        for (int b = 0; b < blocks.Length / 34; b++)
        {
            float[] values = source[(b * 32)..((b + 1) * 32)];
            float scale = values.Max(MathF.Abs) / 127f;
            Assert.Equal((Half)scale, BitConverter.ToHalf(blocks, b * 34));
            for (int i = 0; i < 32; i++)
                Assert.Equal(scale == 0 ? 0 : (int)MathF.Round(values[i] * (1f / scale)), (sbyte)blocks[b * 34 + 2 + i]);
        }
    }
}
