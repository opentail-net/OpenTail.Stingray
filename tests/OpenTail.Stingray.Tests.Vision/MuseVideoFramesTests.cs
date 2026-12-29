using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class MuseVideoFramesTests
{
    [Fact]
    public void SamplesEvenCountUsingLlamaCppFloat32Linspace()
    {
        var clip = MuseVideoFrames.Sample(101, 25);
        Assert.Equal(new[] { 0, 14, 28, 42, 57, 71, 85, 100 }, clip.FrameIndices);
        Assert.Equal(4, clip.Groups.Count);
        Assert.Equal(new MuseVideoFrames.Group(2, 3, 28.0 / 25), clip.Groups[1]);
        Assert.Equal(new[] { 0 }, MuseVideoFrames.Sample(1, 30).FrameIndices);
        Assert.Equal(new MuseVideoFrames.Group(0, 0, 0), MuseVideoFrames.Sample(1, 30).Groups[0]);
        Assert.Equal(600, MuseVideoFrames.Sample(100000, 25).FrameIndices.Length);
        Assert.Throws<ArgumentOutOfRangeException>(() => MuseVideoFrames.Sample(10, double.NaN));
    }

    [Fact]
    public void TimedRunsPairNearbyFramesAndRepeatSparseOrUnpairedFrames()
    {
        var items = MuseVideoFrames.Layout(7, [null, 0, 0.5, 1.5, 2.0, 0, 0.5]);
        Assert.Equal(3, items.Count);
        Assert.False(items[0].IsVideo);
        Assert.Equal(0, items[0].ImageIndex);
        Assert.Equal(new[] {
            new MuseVideoFrames.Group(1, 2, 0),
            new MuseVideoFrames.Group(3, 4, 1.5)
        }, items[1].Groups);
        Assert.Equal(new[] { new MuseVideoFrames.Group(5, 6, 0) }, items[2].Groups);
        var sparse = MuseVideoFrames.Layout(3, [0, 1, 2])[0].Groups!;
        Assert.Equal(new[] {
            new MuseVideoFrames.Group(0, 0, 0),
            new MuseVideoFrames.Group(1, 1, 1),
            new MuseVideoFrames.Group(2, 2, 2)
        }, sparse);
        Assert.All(MuseVideoFrames.Layout(2, [0]), item => Assert.False(item.IsVideo));
        Assert.Throws<ArgumentOutOfRangeException>(() => MuseVideoFrames.Layout(1, [double.NaN]));
    }

    [Fact]
    public void PromptUsesOneClipWrapperAndFirstFrameLabels()
    {
        var groups = new[] { new MuseVideoFrames.Group(0, 1, 0.25), new MuseVideoFrames.Group(2, 2, 1.75) };
        var pieces = MuseVideoFrames.Prompt(groups);
        Assert.Equal(new[] {
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.Marker, "<|vid_start|>", -1),
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.Text, "Time: 0.2s", -1),
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.VisionRows, null, 0),
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.Marker, "<|vid_frame_separator|>", -1),
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.Text, "Time: 1.8s", -1),
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.VisionRows, null, 1),
            new MuseVideoFrames.Piece(MuseVideoFrames.PieceKind.Marker, "<|vid_end|>", -1)
        }, pieces);
        Assert.Throws<ArgumentException>(() => MuseVideoFrames.Prompt([]));
    }
}
