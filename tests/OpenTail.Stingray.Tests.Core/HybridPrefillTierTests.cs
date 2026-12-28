using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

public sealed class HybridPrefillTierTests
{
    [Fact]
    public void DescriptorLimitsThe4096TierToMeasuredFamily()
    {
        Assert.True(ArchitectureRegistry.Find("qwen35")!.TwoTokenPrefillTier4096);
        Assert.False(ArchitectureRegistry.Find("qwen35moe")!.TwoTokenPrefillTier4096);
    }

    [Theory]
    [InlineData(2, 2560, DType.Q4_K, true, false, true, true)]
    [InlineData(2, 4096, DType.Q6_K, true, true, false, true)]
    [InlineData(2, 4096, DType.Q6_K, true, false, false, false)]
    [InlineData(2, 4096, DType.Q6_K, true, true, true, false)]
    [InlineData(2, 1024, DType.Q4_K, true, true, false, false)]
    [InlineData(3, 4096, DType.Q4_K, true, true, false, false)]
    [InlineData(2, 4096, DType.Q8_0, true, true, false, false)]
    [InlineData(2, 4096, DType.Q4_K, false, true, false, false)]
    public void SelectsOnlyMeasuredTwoTokenShapes(int tokens, int width, DType dtype, bool enabled, bool denseQwen35, bool fastGemm, bool expected) =>
        Assert.Equal(expected, HybridGdnForwardPass.UseTwoInputPrefillTier(tokens, width, dtype, enabled, denseQwen35, fastGemm));
}
