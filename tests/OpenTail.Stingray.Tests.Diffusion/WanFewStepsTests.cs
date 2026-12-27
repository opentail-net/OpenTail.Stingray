using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Which files of Wan 2.2 5B draw in a few steps, and the noise levels and times their makers use.</summary>
public sealed class WanFewStepsTests
{
    [Theory]
    [InlineData("FastWan2.2-TI2V-5B-q8_0.gguf", true, WanFewSteps.FastWan)]
    [InlineData("Wan2.2-TI2V-5B-Turbo-Q8_0.gguf", true, WanFewSteps.Turbo)]
    [InlineData("wan2.2_ti2v_5b_turbo.safetensors", true, WanFewSteps.Turbo)]
    [InlineData("Wan2.2-TI2V-5B-Q8_0.gguf", true, WanFewSteps.None)]
    [InlineData("wan2.1-t2v-1.3b-turbo.gguf", false, WanFewSteps.None)]
    public void TheFileName_TellsTheVersion(string name, bool is5B, WanFewSteps want) => Assert.Equal(want, WanPipeline.FewStepsOf(name, is5B));

    [Fact]
    public void FastWan_HasThreeFixedLevels()
    {
        var (steps, guidance, shift) = WanPipeline.DefaultsOf(WanFewSteps.FastWan, is5B: true);
        Assert.Equal((3, 1f), (steps, guidance));
        Assert.Equal([1000f, 757f, 522f], Times(WanFewSteps.FastWan, steps, shift));
    }

    /// <summary>The makers' list 1000, 750, 500, 250, moved by the shift and cut to whole numbers.</summary>
    [Theory]
    [InlineData(5f, new[] { 1000f, 937f, 833f, 625f })]
    [InlineData(8f, new[] { 1000f, 960f, 888f, 727f })]
    public void Turbo_HasTheMakersTimes(float shift, float[] want) => Assert.Equal(want, Times(WanFewSteps.Turbo, 4, shift));

    [Fact]
    public void Turbo_DrawsInFourSteps_WithoutGuidance()
    {
        var (steps, guidance, _) = WanPipeline.DefaultsOf(WanFewSteps.Turbo, is5B: true);
        Assert.Equal((4, 1f), (steps, guidance));
    }

    [Fact]
    public void OtherModels_KeepTheirFractionsOfATime()
    {
        Assert.Equal((50, 5f, 5f), WanPipeline.DefaultsOf(WanFewSteps.None, is5B: true));
        Assert.Equal((20, 6f, 3f), WanPipeline.DefaultsOf(WanFewSteps.None, is5B: false));
        Assert.Equal(937.5f, WanPipeline.TimeOf(WanFewSteps.None, 0.9375f));
    }

    private static float[] Times(WanFewSteps fewSteps, int steps, float shift)
    {
        var levels = WanPipeline.LevelsOf(fewSteps, steps, shift);
        Assert.Equal(steps + 1, levels.Length);
        Assert.Equal(0f, levels[^1]);
        return [.. levels[..^1].Select(level => WanPipeline.TimeOf(fewSteps, level))];
    }
}
