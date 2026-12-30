using OpenTail.Stingray.Cli;

namespace OpenTail.Stingray.Tests.Cli;

/// <summary>Picture model families whose names contain each other's.</summary>
public sealed class ImageRoutingTests
{
    [Theory]
    [InlineData("Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", true)]
    [InlineData("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", true)]
    [InlineData("wan2.2_t2v_low_noise_14B_Q4_K_S.gguf", false)]
    [InlineData("Wan2.2-TI2V-5B-Turbo-Q8_0.gguf", false)]
    public void WanA14BI2V_IsTheWanVariantThatAcceptsAStartImage(string file, bool expected)
    {
        string path = "F:/models/wan/" + file;
        Assert.Equal(expected, ImageCommand.IsWanA14BI2V(path));
        Assert.Equal(expected || ImageCommand.IsWan5B(path), ImageCommand.ReadsInitImage(path));
    }

    [Theory]
    [InlineData("Krea-2-Turbo-Q4_K_M.gguf", true)]
    [InlineData("krea2_turbo.gguf", true)]
    [InlineData("Krea-2-Base-Q4_K_M.gguf", true)]       // Raw, the undistilled base
    [InlineData("krea2_raw-Q4_K_M.gguf", true)]
    [InlineData("flux1-krea-dev-Q4_K_S.gguf", false)]   // a FLUX.1
    [InlineData("qwen-image-2.1-turbo-Q4_K_M.gguf", false)]
    public void Krea2_IsToldFromFlux1Krea(string file, bool expected) => Assert.Equal(expected, ImageCommand.IsKrea2("F:/models/krea-2-turbo/" + file));

    [Theory]
    [InlineData("flux-3-image-klein-Q4_K_M.gguf", true)]
    [InlineData("flux-3-image-klein-base-Q4_K_M.gguf", true)]
    [InlineData("FLUX3-klein.gguf", true)]
    [InlineData("flux.3-klein.gguf", true)]
    [InlineData("flux_3_klein.gguf", true)]
    [InlineData("flux-2-klein-4b-Q4_K_M.gguf", false)]   // FLUX.2 Klein
    [InlineData("flux2-dev-Q4_K_S.gguf", false)]
    [InlineData("flux1-schnell-q4_k.gguf", false)]
    [InlineData("Krea-2-Turbo-Q4_K_M.gguf", false)]
    public void Flux3_IsToldFromItsNeighbours(string file, bool expected) => Assert.Equal(expected, ImageCommand.IsFlux3("F:/models/diffusion/flux3-klein/" + file));

    [Theory]
    [InlineData("mage_flow_turbo_bf16.safetensors", true)]
    [InlineData("Mage-Flow-Edit-Turbo.safetensors", true)]
    [InlineData("qwen-image-Q3_K_S.gguf", false)]   // "image" holds "mage"
    [InlineData("image_flow.safetensors", false)]
    public void MageFlow_IsToldByItsName(string file, bool expected) => Assert.Equal(expected, ImageCommand.IsMageFlow("F:/models/mage-flow/" + file));

    [Theory]
    [InlineData("minimax_h3_image_pruned-Q4_K_M.gguf", true)]
    [InlineData("MiniMax-H3-Image-Q5_K_M.gguf", true)]
    [InlineData("minimax_h3_fl2va_pruned-Q4_K_M.gguf", false)]   // the one for video
    public void H3Image_IsToldByItsName(string file, bool expected) => Assert.Equal(expected, ImageCommand.IsH3Image("F:/models/minimax-h3-image/" + file));

    /// <summary>Chroma has no "flux" in its name and must not fall to Stable Diffusion, which takes every name it does not know.</summary>
    [Theory]
    [InlineData("Chroma1-HD-Q4_K_M.gguf", true)]
    [InlineData("Chroma1-Radiance-latest_x0_0401-Q4_K_L.gguf", true)]
    [InlineData("chroma_flash.safetensors", true)]
    [InlineData("flux1-dev-Q4_K_S.gguf", false)]
    [InlineData("dreamshaper_8.safetensors", false)]
    public void Chroma_IsToldByItsName(string file, bool expected)
    {
        string path = "F:/models/diffusion/chroma1/" + file;
        Assert.Equal(expected, ImageCommand.IsChroma(path));
        if (expected) Assert.False(ImageCommand.ReadsInitImage(path) || ImageCommand.DrawsTwice(path) || ImageCommand.TakesSeveralPictures(path));
    }

    /// <summary>MOSS-Image draws from words only; Ideogram 4.6 also changes pictures, several at once, and takes no second pass.</summary>
    [Fact]
    public void MossImageAndIdeogram_SayWhatTheyCanDo()
    {
        const string moss = "F:/models/moss-image/MOSS-Image-SFT-Q4_K_M.gguf", ideogram = "F:/models/ideogram-4.6/ideogram_4.6-Q4_K_M.gguf";
        Assert.True(ImageCommand.IsMossImage(moss) && ImageCommand.IsIdeogram(ideogram));
        Assert.False(ImageCommand.IsMossImage(ideogram) || ImageCommand.IsIdeogram(moss));
        Assert.False(ImageCommand.ReadsInitImage(moss) || ImageCommand.TakesSeveralPictures(moss));
        Assert.True(ImageCommand.ReadsInitImage(ideogram) && ImageCommand.TakesSeveralPictures(ideogram));
        Assert.False(ImageCommand.DrawsTwice(ideogram));
    }
}
