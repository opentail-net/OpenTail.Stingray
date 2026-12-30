using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

public sealed class QwenVideoInputTests
{
    [Fact]
    public void ValidateQwen_AcceptsCompleteChwFrames()
    {
        var video = new QwenVideoInput([new float[3 * 32 * 32], new float[3 * 32 * 32]], 32, 4);
        video.ValidateQwen(32);
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(-1f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    public void ValidateQwen_RejectsInvalidFrameRates(float fps)
    {
        var video = new QwenVideoInput([new float[3 * 32 * 32]], 32, fps);
        Assert.Throws<ArgumentOutOfRangeException>(() => video.ValidateQwen(32));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(31)]
    [InlineData(32 * 1000)]
    public void ValidateQwen_RejectsInvalidDimensions(int side)
    {
        var video = new QwenVideoInput([Array.Empty<float>()], side, 4);
        Assert.Throws<ArgumentOutOfRangeException>(() => video.ValidateQwen(32));
    }

    [Fact]
    public void ValidateQwen_RejectsMissingAndMalformedFrames()
    {
        Assert.Throws<ArgumentException>(() => new QwenVideoInput([], 32, 4).ValidateQwen(32));
        Assert.Throws<ArgumentException>(() => new QwenVideoInput([new float[3 * 32 * 32], new float[1]], 32, 4).ValidateQwen(32));
        Assert.Throws<ArgumentException>(() => new QwenVideoInput([null!], 32, 4).ValidateQwen(32));
    }
}
