using OpenTail.Stingray.Diffusion.KandinskyImageSR;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyImageSrTilingTests
{
    [Fact]
    public void ResolveGrid_UsesOneWholeTileWhenImageFits()
    {
        KandinskyVaeGrid grid = KandinskyImageSrTiling.ResolveGrid(length: 20, side: 32, overlap: 0.25);

        Assert.Equal(20, grid.TileLength);
        Assert.Equal(new[] { 0 }, grid.Positions);
    }

    [Fact]
    public void ResolveGrid_MatchesFlashAlignedTwoTileLayout()
    {
        KandinskyVaeGrid grid = KandinskyImageSrTiling.ResolveGrid(length: 48, side: 32, overlap: 0.5);

        Assert.Equal(32, grid.TileLength);
        Assert.Equal(new[] { 0, 16 }, grid.Positions);
    }

    [Fact]
    public void ResolveGrid_RejectsInvalidDimensionsAndOverlap()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyImageSrTiling.ResolveGrid(0, 32, 0.25));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyImageSrTiling.ResolveGrid(32, 0, 0.25));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyImageSrTiling.ResolveGrid(64, 32, -0.01));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyImageSrTiling.ResolveGrid(64, 32, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyImageSrTiling.ResolveGrid(64, 32, double.NaN));
    }

    [Fact]
    public void BoundaryAwareWindows_CoverAndNormalizeOverlappedTiles()
    {
        const int imageSide = 48;
        KandinskyVaeGrid grid = KandinskyImageSrTiling.ResolveGrid(imageSide, side: 32, overlap: 0.5);
        var accumulator = new float[imageSide * imageSide];
        var weights = new float[imageSide * imageSide];

        for (int tileY = 0; tileY < grid.Positions.Length; tileY++)
        for (int tileX = 0; tileX < grid.Positions.Length; tileX++)
        {
            int top = grid.Positions[tileY];
            int left = grid.Positions[tileX];
            float[] window = KandinskyImageSrTiling.CreateBoundaryAwareWindow(
                grid.TileLength,
                grid.TileLength,
                top: tileY == 0,
                bottom: tileY == grid.Positions.Length - 1,
                left: tileX == 0,
                right: tileX == grid.Positions.Length - 1);

            for (int y = 0; y < grid.TileLength; y++)
            for (int x = 0; x < grid.TileLength; x++)
            {
                int imageIndex = (top + y) * imageSide + left + x;
                float weight = window[y * grid.TileLength + x];
                weights[imageIndex] += weight;
                accumulator[imageIndex] += 2.5f * weight;
            }
        }

        Assert.All(weights, weight => Assert.True(weight > 0f));
        for (int i = 0; i < weights.Length; i++)
            Assert.Equal(2.5f, accumulator[i] / weights[i], precision: 5);
    }

    [Fact]
    public void BoundaryAwareWindow_PreservesImageEdgesAndUsesHannInterior()
    {
        float[] window = KandinskyImageSrTiling.CreateBoundaryAwareWindow(
            height: 4, width: 4, top: true, bottom: false, left: true, right: false);

        Assert.Equal(1f, window[0]);
        Assert.Equal(0.5f, window[3], precision: 6);
        Assert.Equal(0.5f, window[12], precision: 6);
        Assert.Equal(0.25f, window[15], precision: 6);

        float[] interior = KandinskyImageSrTiling.CreateBoundaryAwareWindow(
            height: 4, width: 4, top: false, bottom: false, left: false, right: false);
        Assert.Equal(0f, interior[0]);
        Assert.Equal(0.25f, interior[1 * 4 + 1], precision: 6);
        Assert.Equal(0.25f, interior[3 * 4 + 3], precision: 6);
    }

    [Fact]
    public void CorrectLowFrequencies_PreservesConstantColorDifference()
    {
        const int height = 5, width = 7;
        float[] sr = Enumerable.Repeat(0.4f, 3 * height * width).ToArray();
        float[] reference = Enumerable.Repeat(0.5f, 3 * height * width).ToArray();

        float[] corrected = KandinskyImageSrTiling.CorrectLowFrequencies(sr, reference, height, width);

        Assert.All(corrected, value => Assert.Equal(0.5f, value, precision: 5));
    }

    [Fact]
    public void CorrectLowFrequencies_DoesNotReproduceHighFrequencyCheckerboardDifference()
    {
        const int height = 65, width = 65;
        int planeSize = height * width;
        float[] sr = Enumerable.Repeat(0.5f, 3 * planeSize).ToArray();
        float[] reference = sr.ToArray();
        for (int channel = 0; channel < 3; channel++)
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            reference[channel * planeSize + y * width + x] += ((x + y) & 1) == 0 ? 0.1f : -0.1f;

        float[] corrected = KandinskyImageSrTiling.CorrectLowFrequencies(sr, reference, height, width);
        int center = 32 * width + 32;

        for (int channel = 0; channel < 3; channel++)
            Assert.Equal(0.5f, corrected[channel * planeSize + center], precision: 5);
    }

    [Fact]
    public void CorrectLowFrequencies_MatchesPinnedTorchReferenceAtEdgesAndInterior()
    {
        // Captured from PyTorch 2.11 CPU using the pinned upstream fast.py wavelet path.
        // The input has distinct smooth RGB patterns and exercises all five dilations.
        const int height = 35, width = 37;
        int planeSize = height * width;
        var sr = new float[3 * planeSize];
        var reference = new float[3 * planeSize];
        for (int channel = 0; channel < 3; channel++)
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            int index = channel * planeSize + y * width + x;
            sr[index] = 0.35f + 0.08f * MathF.Sin(x * 0.13f + y * 0.07f + channel);
            reference[index] = 0.5f + 0.1f * MathF.Cos(x * 0.17f - y * 0.11f + channel * 0.4f);
        }

        float[] corrected = KandinskyImageSrTiling.CorrectLowFrequencies(sr, reference, height, width);
        (int Channel, int Y, int X, float Expected)[] points =
        [
            (0, 0, 0, 0.499641806f), (0, 17, 18, 0.474565327f), (0, 34, 36, 0.541834950f),
            (1, 8, 11, 0.521660864f), (1, 28, 29, 0.511274815f),
            (2, 3, 33, 0.532168269f), (2, 20, 4, 0.490981698f), (2, 34, 0, 0.467185616f)
        ];
        foreach (var (channel, y, x, expected) in points)
            Assert.InRange(MathF.Abs(corrected[channel * planeSize + y * width + x] - expected), 0f, 2e-6f);
    }

    [Fact]
    public void CorrectLowFrequencies_ClampsOutputAndChecksPlanarShape()
    {
        float[] sr = Enumerable.Repeat(0.98f, 3 * 2 * 3).ToArray();
        float[] reference = Enumerable.Repeat(1f, 3 * 2 * 3).ToArray();
        float[] corrected = KandinskyImageSrTiling.CorrectLowFrequencies(sr, reference, 2, 3);

        Assert.All(corrected, value => Assert.InRange(value, 0f, 1f));
        float[] wrongShape = sr[1..];
        Assert.Throws<ArgumentException>(() => KandinskyImageSrTiling.CorrectLowFrequencies(wrongShape, reference, 2, 3));
    }
}
