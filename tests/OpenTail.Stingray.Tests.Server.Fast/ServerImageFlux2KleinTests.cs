namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Which FLUX.2 files the server's image route takes: the distilled Klein 4B with its folders beside it, nothing else.</summary>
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

    [Theory]
    [InlineData("flux2-dev-Q4_K_S.gguf")]
    [InlineData("flux-2-klein-9b.safetensors")]
    [InlineData("flux-2-klein-base-4b.safetensors")]
    [InlineData("flux-2-klein-4b-Q4_K_S.gguf")]
    public void OtherFlux2Files_AreRefused(string name)
    {
        using var generator = new ServerImageGenerator(Write(1, name));
        Assert.Null(generator.FamilyName);
        Assert.Contains("FLUX.2 Klein 4B", generator.Unsupported());
    }
}
