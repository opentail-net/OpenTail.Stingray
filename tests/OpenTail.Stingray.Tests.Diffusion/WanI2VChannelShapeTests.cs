using OpenTail.Stingray.Diffusion.Wan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanI2VChannelShapeTests
{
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
    }
}
