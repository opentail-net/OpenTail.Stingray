using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class Lfm3VideoLayoutTests
{
    [Fact]
    public void SampledFrames_ArePairedAndLabelledOnSourceClock()
    {
        var plan = Lfm3VideoPlan.Create(9, 2, 256, 256);
        Assert.Equal(Enumerable.Range(0, 9), plan.FrameIndices);
        Assert.Equal((256, 256), (plan.Width, plan.Height));
        Assert.Equal(64, plan.RowsPerGroup);
        Assert.Equal(320, plan.RowCount);
        Assert.Equal(new[] { "<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>", "<4.0 seconds>" },
            plan.Groups.Select(g => g.Label));
        Assert.Equal(new Lfm3VideoGroup(8, 8, 4), plan.Groups[^1]);
    }

    [Fact]
    public void Sampling_UsesEvenRoundingAndCapsOmniFrames()
    {
        var plan = Lfm3VideoPlan.Create(10000, 10, 640, 480);
        Assert.Equal(384, plan.FrameIndices.Length);
        Assert.Equal(0, plan.FrameIndices[0]);
        Assert.Equal(9999, plan.FrameIndices[^1]);
        Assert.All(plan.FrameIndices.Zip(plan.FrameIndices.Skip(1)), p => Assert.True(p.First < p.Second));
        Assert.Equal("<0.2 seconds>", Lfm3VideoPlan.FormatTimestamp(0.25));
        Assert.Equal("<0.1 seconds>", Lfm3VideoPlan.FormatTimestamp(0.15));
    }

    [Fact]
    public void SparseTimestamps_KeepDistantFramesSeparate()
    {
        var plan = Lfm3VideoPlan.FromTimestamps(256, 256, [0, 0.5, 3, 3.5, 8], 0.75);
        Assert.Equal(new[] { new Lfm3VideoGroup(0, 1, 0.25), new Lfm3VideoGroup(2, 3, 3.25), new Lfm3VideoGroup(4, 4, 8) },
            plan.Groups);
        Assert.Throws<ArgumentException>(() => Lfm3VideoPlan.FromTimestamps(256, 256, [1, double.NaN]));
        Assert.Throws<ArgumentException>(() => Lfm3VideoPlan.FromTimestamps(256, 256, [2, 1]));
        Assert.Throws<ArgumentException>(() => Lfm3SoundtrackLayout.Split(plan, 100, out _));
    }

    [Fact]
    public void Soundtrack_IsTrimmedAndPlacedAfterTheMatchingVisualGroup()
    {
        var plan = Lfm3VideoPlan.Create(9, 2, 256, 256);
        var pieces = Lfm3SoundtrackLayout.Split(plan, 90000, out long samples);
        Assert.Equal(72000, samples);
        Assert.Equal(new[] { 12, 13, 13, 12, 7 }, pieces.Select(p => p.RowCount));
        Assert.Equal(new[] { 0, 12, 25, 38, 50 }, pieces.Select(p => p.RowStart));
        var layout = Lfm3VideoLayout.Build(plan, pieces);
        Assert.Equal(Lfm3VideoLayout.VisionStart, layout[0].Text);
        Assert.Equal(Lfm3VideoLayout.VisionEnd, layout[^1].Text);
        Assert.Equal(5, layout.Count(p => p.Kind == Lfm3VideoPieceKind.VisionRows));
        Assert.Equal(57, layout.Where(p => p.Kind == Lfm3VideoPieceKind.AudioRows).Sum(p => p.RowCount));
        for (int i = 0; i < layout.Count; i++)
            if (layout[i].Kind == Lfm3VideoPieceKind.AudioRows)
            {
                Assert.Equal(Lfm3VideoPieceKind.Marker, layout[i - 1].Kind);
                Assert.Equal(Lfm3VideoLayout.VisionEnd, layout[i - 1].Text);
                Assert.Equal(layout[i].Group, layout[i - 2].Group);
            }
        var inner = Lfm3VideoLayout.Build(plan, pieces, inner: true);
        Assert.Equal(layout.Skip(1).Take(layout.Count - 2), inner);
        Assert.Throws<ArgumentException>(() => Lfm3VideoLayout.Build(plan, [pieces[1]]));
    }

    [Fact]
    public void ShortSoundtrack_DoesNotAddRowsToLaterGroups()
    {
        var plan = Lfm3VideoPlan.Create(9, 2, 256, 256);
        var pieces = Lfm3SoundtrackLayout.Split(plan, 8000, out long samples);
        Assert.Equal(8000, samples);
        Assert.Single(pieces);
        Assert.Equal(0, pieces[0].Group);
        Assert.Single(Lfm3VideoLayout.Build(plan, pieces), p => p.Kind == Lfm3VideoPieceKind.AudioRows);
        Assert.Empty(Lfm3SoundtrackLayout.Split(plan, 0, out _));
    }
}
