namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Which FLUX.2 files the server's image route takes: the distilled Klein 4B and 9B with their folders or files beside them, nothing else.</summary>
public sealed class ServerImageFlux2KleinTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("stingray-klein-test-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(int bytes, params string[] parts)
    {
        string path = Path.Combine([_dir, .. parts]);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, new byte[bytes]);
        return path;
    }

    [Fact]
    public void Klein4B_WithItsFolders_IsSupported_AndItsWholeSizeIsCounted()
    {
        string model = Write(100, "flux-2-klein-4b.safetensors");
        Write(40, "text_encoder", "model-00001-of-00002.safetensors");
        Write(30, "text_encoder", "model-00002-of-00002.safetensors");
        Write(7, "tokenizer", "tokenizer.json");
        Write(5, "vae", "diffusion_pytorch_model.safetensors");
        using var generator = new ServerImageGenerator(model);

        Assert.Null(generator.Unsupported());
        Assert.Equal("FLUX.2 Klein 4B", generator.FamilyName);
        Assert.Equal(182L, ServerImageGenerator.FootprintBytes(model));
    }

    [Theory]
    [InlineData(ServerBackend.Auto, ServerBackend.Auto, 0, ServerBackend.Auto)]    // chat on the CPU: the card is free for pictures
    [InlineData(ServerBackend.Auto, ServerBackend.Auto, -1, ServerBackend.Cpu)]    // chat on the card: pictures stay off it
    [InlineData(ServerBackend.Auto, ServerBackend.Vulkan, 20, ServerBackend.Cpu)]
    [InlineData(ServerBackend.Auto, ServerBackend.Cpu, -1, ServerBackend.Auto)]    // Cpu overrides the layer count
    [InlineData(ServerBackend.Vulkan, ServerBackend.Auto, -1, ServerBackend.Vulkan)]
    [InlineData(ServerBackend.Cpu, ServerBackend.Auto, 0, ServerBackend.Cpu)]
    public void PicturesUseTheCard_UnlessTheChatModelDoes(ServerBackend images, ServerBackend chat, int layers, ServerBackend expected) =>
        Assert.Equal(expected, ServerImageGenerator.BackendFor(new OpenTailStingrayServerOptions { ImageBackend = images, Backend = chat, NGpuLayers = layers }));

    [Fact]
    public void ImageBackend_IsReadFromTheEnvironment_AndCudaIsRefusedWithAReason()
    {
        var options = new OpenTailStingrayServerOptions();
        ServerEnvironmentOverrides.Apply(options, name => name == "STINGRAY_IMAGE_BACKEND" ? "cuda" : null);
        Assert.Equal(ServerBackend.Cuda, options.ImageBackend);
        using var generator = new ServerImageGenerator(Write(1, "flux-2-klein-4b.safetensors"), options.ImageBackend);
        Assert.Contains("CUDA", generator.Unsupported());
    }

    [Fact]
    public void Sd35_FindsItsFilesInItsSubfolder_AndUsesT5OnlyWhenThere()
    {
        string model = Write(100, "sd3.5_medium-Q4_K_M.gguf");
        using var generator = new ServerImageGenerator(model);
        Assert.Contains("text_encoder_2/", generator.Unsupported());

        Write(20, "sd35-medium-aux", "text_encoder", "model.fp16.safetensors");
        Write(30, "sd35-medium-aux", "text_encoder_2", "model.fp16.safetensors");
        Write(5, "sd35-medium-aux", "vae", "diffusion_pytorch_model.safetensors");
        Write(1, "clip_tokenizer.json");
        Assert.Null(generator.Unsupported());
        Assert.Equal("Stable Diffusion 3.5", generator.FamilyName);
        Assert.Equal(156L, ServerImageGenerator.FootprintBytes(model));

        Write(50, "t5xxl_fp8_e4m3fn.safetensors");
        Assert.Equal(206L, ServerImageGenerator.FootprintBytes(model));
    }

    [Fact]
    public void Klein4B_NamesTheMissingFolders()
    {
        string model = Write(1, "flux-2-klein-4b.safetensors");
        Write(1, "tokenizer", "tokenizer.json");
        Directory.CreateDirectory(Path.Combine(_dir, "text_encoder")); // there, but empty
        using var generator = new ServerImageGenerator(model);

        string? why = generator.Unsupported();
        Assert.NotNull(why);
        Assert.Contains("text_encoder/", why);
        Assert.Contains("vae/diffusion_pytorch_model.safetensors", why);
        Assert.DoesNotContain("tokenizer/,", why);
    }

    [Fact]
    public void Klein9B_TakesAQwen3GgufAndTheVae_FromItsFolderOrOneUp()
    {
        string model = Write(100, "klein-9b", "flux-2-klein-9b-Q4_K_M.gguf");
        Write(9, "Qwen3-4B-Q4_K_M.gguf");      // the 4B's text encoder is not the 9B's
        using var generator = new ServerImageGenerator(model);
        Assert.Equal("FLUX.2 Klein 9B", generator.FamilyName);
        Assert.Contains("Qwen3-8B*.gguf", generator.Unsupported());

        Write(40, "klein-9b", "Qwen3-8B-Q4_K_M.gguf");
        Write(5, "flux2-vae.safetensors");
        Assert.Null(generator.Unsupported());
        Assert.Equal(145L, ServerImageGenerator.FootprintBytes(model));
    }

    [Theory]
    [InlineData("flux2-dev-Q4_K_S.gguf")]
    [InlineData("flux-2-klein-base-4b.safetensors")]
    [InlineData("flux-2-klein-base-9b-Q4_K_M.gguf")]
    public void OtherFlux2Files_AreRefused(string name)
    {
        using var generator = new ServerImageGenerator(Write(1, name));
        Assert.Null(generator.FamilyName);
        Assert.Contains("FLUX.2 Klein (4B and 9B)", generator.Unsupported());
    }
}
