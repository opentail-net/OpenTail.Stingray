using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanPipelineLoadTests
{
    [Fact]
    public void ExplicitMissingVae_ReportsTheRequestedFileBeforeOpeningTheModel()
    {
        string missing = Path.Combine(Path.GetTempPath(), $"missing-wan-vae-{Guid.NewGuid():N}.safetensors");
        var error = Assert.Throws<FileNotFoundException>(() => WanPipeline.Load("unused-model.gguf", missing));
        Assert.Equal(missing, error.FileName);
        Assert.Contains("VAE", error.Message);
    }

    private static WanPipeline Pipeline(int inputChannels)
    {
        var weights = new MadeUpWeights(("patch_embedding.weight", 128 * inputChannels * 4, 0f), ("patch_embedding.bias", 128, 0f));
        var vae = new MadeUpWeights();
        return new WanPipeline(weights, vae, new WanModel(weights), new WanVaeDecoder3D(vae), "synthetic");
    }

    [Fact]
    public void A14BI2VRequiresAPicture()
    {
        using var pipeline = Pipeline(36);
        var error = Assert.Throws<ArgumentException>(() => pipeline.Generate("", width: 16, height: 16, outputPath: null));
        Assert.Equal("initImageRgb", error.ParamName);
    }

    [Fact]
    public void A14BI2VRoutesThePictureToTheCausalVaeEncoder()
    {
        using var pipeline = Pipeline(36);
        // The synthetic VAE has no tensors: reaching the first encoder weight proves routing without a model download.
        var error = Assert.Throws<InvalidOperationException>(() => pipeline.Generate("", width: 16, height: 16,
            numFrames: 5, outputPath: null, initImageRgb: new float[3 * 16 * 16]));
        Assert.Contains("encoder.conv1.weight", error.Message);
    }

    [Fact]
    public void TextOnlyModelRejectsPicturesAndMismatchedExperts()
    {
        using var pipeline = Pipeline(16);
        using var weights = new MadeUpWeights(("patch_embedding.weight", 128 * 36 * 4, 0f), ("patch_embedding.bias", 128, 0f));
        using var high = new WanModel(weights);
        Assert.Throws<NotSupportedException>(() => pipeline.Generate("", width: 16, height: 16, initImageRgb: new float[3 * 16 * 16]));
        var error = Assert.Throws<ArgumentException>(() => pipeline.Generate("", width: 16, height: 16, highNoiseTransformer: high));
        Assert.Equal("highNoiseTransformer", error.ParamName);
    }
}
