using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Vision;

public sealed class Gemma4VImageSizingTests
{
    [Theory]
    [InlineData(480, 480, 480, 480)]
    [InlineData(960, 480, 960, 480)]
    [InlineData(48, 48, 432, 432)]
    [InlineData(1920, 1080, 1056, 576)]
    public void TargetSize_AlignsAndRespectsPixelBudget(int width, int height, int expectedW, int expectedH)
    {
        var (w, h) = Gemma4VImageSizing.TargetSize(width, height, 16, 3);
        Assert.Equal((expectedW, expectedH), (w, h));
        Assert.Equal(0, w % 48);
        Assert.Equal(0, h % 48);
        Assert.InRange((long)w * h, 48L * 48, 280L * 48 * 48);
    }

    [Fact]
    public void TargetSize_HandlesExtremeAspectRatiosAndRejectsInvalidInputs()
    {
        var (w, h) = Gemma4VImageSizing.TargetSize(1, 10000, 16, 3);
        Assert.Equal(48, w);
        Assert.True(h >= 48 && h <= 280 * 48);
        Assert.Throws<ArgumentOutOfRangeException>(() => Gemma4VImageSizing.TargetSize(0, 10, 16, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => Gemma4VImageSizing.TargetSize(10, 10, 16, 3, 99));
    }
}
