namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The FLUX.1 T5 sequence length per variant, and how a longer or shorter prompt is brought to it. No weights needed.</summary>
public sealed class FluxT5LengthTests
{
    [Theory]
    [InlineData(true, 512)]
    [InlineData(false, 256)]
    public void Length_DependsOnTheVariant(bool guidanceDistilled, int expected) =>
        Assert.Equal(expected, ImagePipeline.FluxT5Length(guidanceDistilled));

    [Fact]
    public void ShortPrompt_IsPaddedWithZero()
    {
        var fitted = ImagePipeline.FitT5Tokens([7, 8, 1], 6, out int dropped);
        Assert.Equal([7, 8, 1, 0, 0, 0], fitted);
        Assert.Equal(0, dropped);
    }

    [Fact]
    public void ExactLength_IsKept()
    {
        var fitted = ImagePipeline.FitT5Tokens([7, 8, 1], 3, out int dropped);
        Assert.Equal([7, 8, 1], fitted);
        Assert.Equal(0, dropped);
    }

    [Fact]
    public void LongPrompt_IsCutAndKeepsTheEos()
    {
        var fitted = ImagePipeline.FitT5Tokens([7, 8, 9, 10, 11, 1], 4, out int dropped);
        Assert.Equal([7, 8, 9, 1], fitted);
        Assert.Equal(2, dropped);
    }
}
