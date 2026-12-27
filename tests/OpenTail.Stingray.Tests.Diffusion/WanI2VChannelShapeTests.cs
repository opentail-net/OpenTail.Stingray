using OpenTail.Stingray.Diffusion.Wan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanI2VChannelShapeTests
{
    [Fact]
    public void WanA14B_UsesItsPublishedSamplingDefaults() =>
        Assert.Equal((40, 3.5f, 5f), WanPipeline.DefaultsOf(WanFewSteps.None, is5B: false, isA14B: true, isI2V: true));

    [Fact]
    public void WanA14BTextToVideo_UsesItsPublishedSamplingDefaults() =>
        Assert.Equal((40, 3f, 12f), WanPipeline.DefaultsOf(WanFewSteps.None, is5B: false, isA14B: true));

    [Fact]
    public void WanModel_DetectsI2VInputAndOutputChannelWidthsSeparately()
    {
        const int dim = 5120;
        using var weights = new MadeUpWeights(
            ("patch_embedding.weight", dim * 36 * 4, 0.01f),
            ("head.modulation", dim * 2, 0.01f),
            ("head.head.weight", dim * 16 * 4, 0.01f));

        using var model = new WanModel(weights, numLayers: 1, dim: dim, numHeads: 40);

        Assert.Equal(36, model.InputChannels);
        Assert.Equal(144, model.InputPatchValues);
        Assert.Equal(16, model.Channels);
        Assert.Equal(64, model.PatchValues);

        var latent = Enumerable.Range(0, 16 * 2 * 2).Select(i => (float)i).ToArray();
        var condition = Enumerable.Range(0, 20 * 2 * 2).Select(i => (float)(1000 + i)).ToArray();
        var packedLatent = WanModel.PackLatents(latent, 1, 2, 2, 16);
        var packedCondition = WanModel.PackLatents(condition, 1, 2, 2, 20);
        var packedInput = model.PackModelInput(latent, condition, 1, 2, 2);

        Assert.Equal(144, packedInput.Length);
        Assert.Equal(packedLatent, packedInput[..64]);
        Assert.Equal(packedCondition, packedInput[64..]);
        Assert.Throws<ArgumentException>(() => model.PackModelInput(latent, null, 1, 2, 2));
    }

    [Fact]
    public void WanModel_RejectsHighLowTransformerPairsWithDifferentShapes()
    {
        using var lowWeights = new MadeUpWeights(
            ("patch_embedding.weight", 5120 * 36 * 4, 0.01f),
            ("head.modulation", 5120 * 2, 0.01f),
            ("head.head.weight", 5120 * 16 * 4, 0.01f));
        using var highWeights = new MadeUpWeights(
            ("patch_embedding.weight", 4096 * 36 * 4, 0.01f),
            ("head.modulation", 4096 * 2, 0.01f),
            ("head.head.weight", 4096 * 16 * 4, 0.01f));
        using var low = new WanModel(lowWeights, numLayers: 1, dim: 5120, numHeads: 40);
        using var high = new WanModel(highWeights, numLayers: 1, dim: 4096, numHeads: 32);

        Assert.Throws<ArgumentException>(() => WanPipeline.ValidateTransformerPair(low, high));
    }

    [Fact]
    public void WanA14BConditioning_PacksFourPlaneFirstFrameMaskBeforeVaeLatent()
    {
        const int latentHeight = 2, latentWidth = 3, temporal = 9;
        var latent = Enumerable.Range(0, 16 * temporal * latentHeight * latentWidth).Select(i => i + 0.25f).ToArray();

        var packed = WanA14BConditioning.Pack(latent, outputFrames: 33, latentHeight, latentWidth);

        int plane = temporal * latentHeight * latentWidth;
        Assert.Equal(20 * plane, packed.Length);
        for (int channel = 0; channel < 4; channel++)
        {
            Assert.All(packed.AsSpan(channel * plane, latentHeight * latentWidth).ToArray(), value => Assert.Equal(1f, value));
            Assert.All(packed.AsSpan(channel * plane + latentHeight * latentWidth, plane - latentHeight * latentWidth).ToArray(), value => Assert.Equal(0f, value));
        }
        Assert.Equal(latent, packed[(4 * plane)..]);
    }

    [Theory]
    [InlineData(32, 2, 2)]
    [InlineData(33, 0, 2)]
    public void WanA14BConditioning_RejectsInvalidClipOrSpatialSize(int outputFrames, int latentHeight, int latentWidth) =>
        Assert.ThrowsAny<ArgumentException>(() => WanA14BConditioning.Pack([], outputFrames, latentHeight, latentWidth));
}
