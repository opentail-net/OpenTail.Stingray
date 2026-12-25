using OpenTail.Stingray.Diffusion.MiniMaxH3Image;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>MiniMax-H3-Image without its files.</summary>
public sealed class H3ImageTests
{
    private static H3BlockShape Shape(bool byHead, int rotaryPairs = 3) => new("b", 1, Hidden: 8, Heads: 2, HeadDim: 8, MlpHidden: 4, rotaryPairs, 1e-5f, "qkv", "out", "up", "down", null, null, byHead, Bias: false);

    /// <summary>The six levels are the model's own; three steps take every other one, and twelve lie halfway between.</summary>
    [Fact]
    public void Sigmas_FollowTheModelsLevels()
    {
        float[] six = H3ImageModel.Sigmas();
        Assert.Equal([1f, 0.96752369f, 0.88754851f, 0.75f, 0.53277391f, 0.23200887f, 0f], six);
        Assert.Equal([six[0], six[2], six[4], 0f], H3ImageModel.Sigmas(3), (a, b) => MathF.Abs(a - b) < 1e-6f);
        Assert.Equal((six[0] + six[1]) / 2, H3ImageModel.Sigmas(12)[1], 1e-6f);
    }

    /// <summary>The first last layer is the base. Its own step has no correction, and a step over several levels takes each correction by its share.</summary>
    [Fact]
    public void HeadWeights_AreTheSharesOfAStep()
    {
        float[] s = H3ImageModel.Sigmas();
        Assert.Equal([1f, 0f, 0f, 0f, 0f, 0f], H3ImageModel.HeadWeights(s[0], s[1]));
        Assert.Equal([1f, 0f, 0f, 1f, 0f, 0f], H3ImageModel.HeadWeights(s[3], s[4]));
        Assert.Equal([1f, 0f, 0f, 0f, 0f, 1f], H3ImageModel.HeadWeights(s[5], s[6]));
        float[] all = H3ImageModel.HeadWeights(1f, 0f);
        Assert.Equal(1f, all[0]);
        Assert.Equal(1f - (s[0] - s[1]), all.Skip(1).Sum(), 1e-6f);
    }

    [Fact]
    public void Axis_SpreadsASquareOver32AndKeepsTheMiddle()
    {
        float[] square = H3ImageModel.Axis(32, 32 * 32), wide = H3ImageModel.Axis(64, 64 * 16), low = H3ImageModel.Axis(16, 64 * 16);
        Assert.Equal((16, 0f, 2f), (square.Length, square[0], square[1]));
        Assert.Equal((32, -16f, 2f), (wide.Length, wide[0], wide[1] - wide[0]));
        Assert.Equal((8, 8f, 2f), (low.Length, low[0], low[1] - low[0]));
    }

    /// <summary>Queries and keys are reordered so that each rotated pair is side by side. Turned that way they must give the products of the model's own order.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RowsOf_GivesTheSameProductsAsTheModelsOwnPairs(bool byHead)
    {
        var shape = Shape(byHead);
        var random = new Random(5);
        const int rows = 4, head = 8, heads = 2, pairs = 3;
        float[] joint = [.. Enumerable.Range(0, rows * 3 * heads * head).Select(_ => random.NextSingle() - 0.5f)];
        var angle = new float[rows, pairs];
        for (int r = 0; r < rows; r++)
            for (int p = 0; p < pairs; p++) angle[r, p] = random.NextSingle() * 6f;
        var (cos, sin) = shape.Rope(rows, (r, to) => { for (int p = 0; p < pairs; p++) to[p] = angle[r, p]; });

        float Stored(int row, int part, int h, int i) => joint[row * 3 * heads * head + (byHead ? (3 * h + part) * head : (part * heads + h) * head) + i];
        float Theirs(int row, int part, int h, int i)
        {
            if (i >= 2 * pairs) return Stored(row, part, h, i);
            int p = i % pairs;
            float a = Stored(row, part, h, p), b = Stored(row, part, h, p + pairs), c = MathF.Cos(angle[row, p]), s = MathF.Sin(angle[row, p]);
            return i < pairs ? a * c - b * s : a * s + b * c;
        }
        float[] Ours(int part)
        {
            int[] order = shape.RowsOf(part);
            float[] values = [.. Enumerable.Range(0, rows).SelectMany(r => order.Select(i => joint[r * 3 * heads * head + i]))];
            OpenTail.Stingray.Diffusion.QwenImage21.QwenImage21RoPE.Apply(values, cos, sin, rows, heads, head);
            return values;
        }
        float[] q = Ours(H3BlockShape.Queries), k = Ours(H3BlockShape.Keys);
        for (int h = 0; h < heads; h++)
            for (int r = 0; r < rows; r++)
                for (int o = 0; o < rows; o++)
                {
                    float theirs = 0, ours = 0;
                    for (int i = 0; i < head; i++)
                    {
                        theirs += Theirs(r, 0, h, i) * Theirs(o, 1, h, i);
                        ours += q[(r * heads + h) * head + i] * k[(o * heads + h) * head + i];
                    }
                    Assert.Equal(theirs, ours, 1e-5f);
                }
        Assert.Equal(byHead ? 2 * head : 2 * heads * head, shape.RowsOf(H3BlockShape.Values)[0]);
    }

    /// <summary>512x512 is 32 cells on a side: three tiles that share half. 1024x1024 takes five.</summary>
    [Fact]
    public void Tiles_CoverASideAndTheirFadesAddUpToOne()
    {
        Assert.Equal([new(0, 0, 0)], H3ImageDecoder.Tiles(16, 16));
        Assert.Equal([0, 8, 16], H3ImageDecoder.Tiles(32, 16).Select(t => t.Start));
        Assert.Equal([0, 12, 24, 36, 48], H3ImageDecoder.Tiles(64, 16).Select(t => t.Start));
        foreach (int side in new[] { 18, 24, 32, 40, 46, 64, 96 })
        {
            var sum = new float[side * 16];
            foreach (var tile in H3ImageDecoder.Tiles(side, 16))
            {
                float[] fade = H3ImageDecoder.Fade(16 * 16, tile.Before * 16, tile.After * 16);
                for (int i = 0; i < fade.Length; i++) sum[tile.Start * 16 + i] += fade[i];
            }
            Assert.All(sum, v => Assert.Equal(1f, v, 1e-5f));
        }
    }

    [Theory]
    [InlineData(512, 512, true)]
    [InlineData(768, 1024, true)]
    [InlineData(512, 528, false)]
    [InlineData(0, 512, false)]
    public void SizeError_WantsMultiplesOf32(int width, int height, bool fits) => Assert.Equal(fits, H3ImagePipeline.SizeError(width, height) is null);
}
