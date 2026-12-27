using OpenTail.Stingray.Diffusion.SDXL;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class SdxlClipSkipTests
{
    [Theory]
    [InlineData(12, 1, 10)] // CLIP-L default: penultimate transformer block
    [InlineData(32, 1, 30)] // CLIP-G default: penultimate transformer block
    [InlineData(12, 2, 9)]  // Pony-style clip skip 2: one block earlier
    [InlineData(32, 2, 29)]
    [InlineData(12, 11, 0)]
    public void LayerIndex_SelectsEarlierBlockForHigherSkip(int layers, int clipSkip, int expectedLayer)
    {
        Assert.Equal(expectedLayer, SdxlClipSkip.LayerIndex(layers, clipSkip));
    }

    [Theory]
    [InlineData(12, 0)]
    [InlineData(12, 12)]
    [InlineData(32, 32)]
    public void LayerIndex_RejectsValuesThatCannotSelectARealBlock(int layers, int clipSkip)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => SdxlClipSkip.LayerIndex(layers, clipSkip));
    }

    [Fact]
    public void PipelineValidation_UsesTheShorterSdxlTextTower()
    {
        SdxlClipSkip.Validate(11);
        Assert.Throws<ArgumentOutOfRangeException>(() => SdxlClipSkip.Validate(12));
    }
}
