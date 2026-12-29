using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.ForwardPass;

public sealed class GemmaEmbedding2VideoSamplingTests
{
    [Theory]
    [InlineData(60, 30, 1, 32, new[] { 0, 30 })]
    [InlineData(300, 30, 1, 3, new[] { 0, 120, 270 })]
    [InlineData(300, 30, 1, 1, new[] { 0 })]
    [InlineData(1, 30, 1, 32, new[] { 0 })]
    [InlineData(2, 0.5, 1, 32, new[] { 0, 0, 1, 1 })]
    public void SamplesAcrossTheSourceDuration(int frames, double fps, double target, int cap, int[] expected)
    {
        Assert.Equal(expected, GemmaEmbedding2Video.SampleFrameIndices(frames, fps, target, cap));
    }

    [Fact]
    public void RejectsInvalidRatesAndBudgets()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaEmbedding2Video.SampleFrameIndices(0, 30));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaEmbedding2Video.SampleFrameIndices(1, double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaEmbedding2Video.SampleFrameIndices(1, 30, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => GemmaEmbedding2Video.SampleFrameIndices(1, 30, 1, 129));
    }
}
