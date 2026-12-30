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
}
