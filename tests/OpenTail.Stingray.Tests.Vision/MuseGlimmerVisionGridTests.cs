using OpenTail.Stingray.Vision;
using Xunit;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class MuseGlimmerVisionGridTests
{
    [Fact]
    public void WindowOrderAndMergeGatherPreserveRasterBlocks()
    {
        int[] order = MuseGlimmerVisionGrid.WindowOrder(6, 4, 4, out int[] offsets);
        Assert.Equal(new[] { 0, 16, 24 }, offsets);
        Assert.Equal(new[] { 0, 1, 2, 3, 6, 7, 8, 9 }, order[..8]);
        int[] gather = MuseGlimmerVisionGrid.MergeGather(6, 4, 2, order);
        Assert.Equal(new[] { 0, 1, 6, 7, 2, 3, 8, 9 }, gather.Take(8).Select(i => order[i]));
        Assert.Equal(Enumerable.Range(0, 24), gather.Select(i => order[i]).Order());
        Assert.Throws<ArgumentException>(() => MuseGlimmerVisionGrid.MergeGather(6, 4, 2, new int[24]));
    }

    [Fact]
    public void PositionInterpolationDistinguishesOriginalAnd15OnNonSquareGrid()
    {
        float[] table = [0, 1, 10, 11];
        int[] raster = Enumerable.Range(0, 8).ToArray();
        float[] ordinary = MuseGlimmerVisionGrid.ResamplePositionTable(table, 2, 1, 4, 2, raster, false);
        float[] original = MuseGlimmerVisionGrid.ResamplePositionTable(table, 2, 1, 4, 2, raster, true);
        Assert.Equal(new float[] { 0, .25f, .75f, 1, 10, 10.25f, 10.75f, 11 }, ordinary);
        Assert.Equal(new float[] { 0, 1, 2.5f, 3.5f, 7.5f, 8.5f, 10, 11 }, original);
    }
}
