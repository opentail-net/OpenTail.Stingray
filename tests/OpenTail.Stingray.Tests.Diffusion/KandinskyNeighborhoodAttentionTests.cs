using OpenTail.Stingray.Diffusion.KandinskyImageSR;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Window geometry and bounded mask layout from Kandinsky Lab's ImageSR Flash fallback.</summary>
public sealed class KandinskyNeighborhoodAttentionTests
{
    [Theory]
    [InlineData(64, 64, 31)]
    [InlineData(30, 40, 29)]
    [InlineData(16, 100, 15)]
    [InlineData(1, 100, 1)]
    [InlineData(100, 2, 1)]
    public void ResolveWindowSize_UsesLargestOddWindowThatFits(int height, int width, int expected)
    {
        Assert.Equal(expected, KandinskyNeighborhoodAttention.ResolveWindowSize(height, width));
    }

    [Fact]
    public void ResolveWindowSize_RejectsEmptyAxes()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyNeighborhoodAttention.ResolveWindowSize(0, 32));
        Assert.Throws<ArgumentOutOfRangeException>(() => KandinskyNeighborhoodAttention.ResolveWindowSize(32, 0));
    }

    [Fact]
    public void QueryTiles_AreRowMajorBoundedAndCoverEveryQueryExactlyOnce()
    {
        const int height = 35, width = 34;
        KandinskyNeighborhoodTile[] tiles = KandinskyNeighborhoodAttention.QueryTiles(height, width).ToArray();

        Assert.Equal(9, tiles.Length);
        Assert.Equal((0, 0), (tiles[0].QueryTop, tiles[0].QueryLeft));
        Assert.Equal((0, 16), (tiles[1].QueryTop, tiles[1].QueryLeft));
        Assert.Equal((0, 32), (tiles[2].QueryTop, tiles[2].QueryLeft));
        Assert.Equal((16, 0), (tiles[3].QueryTop, tiles[3].QueryLeft));
        Assert.Equal((32, 32), (tiles[^1].QueryTop, tiles[^1].QueryLeft));

        var covered = new bool[height * width];
        foreach (KandinskyNeighborhoodTile tile in tiles)
        {
            Assert.InRange(tile.QueryHeight, 1, KandinskyNeighborhoodAttention.QueryTileSide);
            Assert.InRange(tile.QueryWidth, 1, KandinskyNeighborhoodAttention.QueryTileSide);
            Assert.InRange(tile.KeyHeight, 1, KandinskyNeighborhoodAttention.QueryTileSide + tile.WindowSize - 1);
            Assert.InRange(tile.KeyWidth, 1, KandinskyNeighborhoodAttention.QueryTileSide + tile.WindowSize - 1);
            Assert.InRange(tile.KeyTop, 0, height - tile.KeyHeight);
            Assert.InRange(tile.KeyLeft, 0, width - tile.KeyWidth);

            for (int y = tile.QueryTop; y < tile.QueryTop + tile.QueryHeight; y++)
            for (int x = tile.QueryLeft; x < tile.QueryLeft + tile.QueryWidth; x++)
            {
                int index = y * width + x;
                Assert.False(covered[index]);
                covered[index] = true;
            }
        }

        Assert.All(covered, value => Assert.True(value));
    }

    [Fact]
    public void CreateMask_ShiftsFullWindowsInwardAtEveryImageEdge()
    {
        KandinskyNeighborhoodTile[] tiles = KandinskyNeighborhoodAttention.QueryTiles(64, 64).ToArray();
        KandinskyNeighborhoodTile first = tiles.Single(tile => tile.QueryTop == 0 && tile.QueryLeft == 0);
        KandinskyNeighborhoodTile middle = tiles.Single(tile => tile.QueryTop == 16 && tile.QueryLeft == 16);
        KandinskyNeighborhoodTile last = tiles.Single(tile => tile.QueryTop == 48 && tile.QueryLeft == 48);
        bool[] firstMask = first.CreateMask();
        bool[] middleMask = middle.CreateMask();
        bool[] lastMask = last.CreateMask();

        Assert.Equal((0, 0, 31, 31), (first.KeyTop, first.KeyLeft, first.KeyHeight, first.KeyWidth));
        AssertAllowed(first, firstMask, 0, 0, 0, 0, expected: true);
        AssertAllowed(first, firstMask, 0, 0, 30, 30, expected: true);

        Assert.Equal((1, 1, 46, 46), (middle.KeyTop, middle.KeyLeft, middle.KeyHeight, middle.KeyWidth));
        AssertAllowed(middle, middleMask, 16, 16, 1, 1, expected: true);
        AssertAllowed(middle, middleMask, 16, 16, 31, 31, expected: true);
        AssertAllowed(middle, middleMask, 16, 16, 32, 16, expected: false);

        Assert.Equal((33, 33, 31, 31), (last.KeyTop, last.KeyLeft, last.KeyHeight, last.KeyWidth));
        AssertAllowed(last, lastMask, 63, 63, 33, 33, expected: true);
        AssertAllowed(last, lastMask, 63, 63, 63, 63, expected: true);
    }

    [Fact]
    public void CreateMask_UsesRowMajorQueryAndKeyOrder()
    {
        KandinskyNeighborhoodTile tile = Assert.Single(KandinskyNeighborhoodAttention.QueryTiles(2, 3));
        bool[] mask = tile.CreateMask();

        Assert.Equal(6 * 6, mask.Length);
        for (int query = 0; query < 6; query++)
        for (int key = 0; key < 6; key++)
            Assert.Equal(query == key, mask[query * 6 + key]);
    }

    private static void AssertAllowed(
        KandinskyNeighborhoodTile tile,
        bool[] mask,
        int queryY,
        int queryX,
        int keyY,
        int keyX,
        bool expected)
    {
        int queryIndex = (queryY - tile.QueryTop) * tile.QueryWidth + queryX - tile.QueryLeft;
        int keyIndex = (keyY - tile.KeyTop) * tile.KeyWidth + keyX - tile.KeyLeft;
        Assert.Equal(expected, mask[queryIndex * tile.KeyCount + keyIndex]);
    }
}
