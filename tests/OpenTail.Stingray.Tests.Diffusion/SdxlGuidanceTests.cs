using OpenTail.Stingray.Diffusion.SDXL;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class SdxlGuidanceTests
{
    [Theory]
    [InlineData(0f, false)]
    [InlineData(0.5f, false)]
    [InlineData(1f, false)]
    [InlineData(1.01f, true)]
    [InlineData(5f, true)]
    public void GuidanceOnlyUsesUnconditionalPredictionAboveOne(float guidance, bool expected)
    {
        Assert.Equal(expected, SdxlPipeline.UsesGuidance(guidance));
    }
}
