using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Which requests for a second pass the picture route takes.</summary>
public sealed class ServerImageSecondPassTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("stingray-second-pass-").FullName;
    public void Dispose() { try { Directory.Delete(_folder, true); } catch (IOException) { } }

    [Theory]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 2f, 0.25f, null)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1024, 2f, 0.25f, "2048x2048")]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 1f, 0.25f, "factor")]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 2f, 0f, "strength")]
    [InlineData("flux1-schnell-Q4_K_S.gguf", 512, 2f, 0.25f, "SDXL")]
    public async Task OnlySdxl_WithinTheLimits(string file, int side, float factor, float strength, string? refusal)
    {
        using var generator = new ServerImageGenerator(ModelFile(file));
        var secondPass = new SecondPass(factor, strength);

        string? answer = generator.RefusesSecondPass(secondPass, side, side);

        if (refusal is null) { Assert.Null(answer); return; }
        Assert.Contains(refusal, answer);
        await Assert.ThrowsAnyAsync<Exception>(() => generator.GenerateAsync("p", null, side, side, 1, seed: 1, steps: -1, guidance: -1f, TestContext.Current.CancellationToken, secondPass));
    }

    // Without 'second_pass' the route's picture has the size that was asked for, however it is drawn.
    [Theory]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1024, 1024, true)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1024, 768, true)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 512, false)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1536, 1536, false)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1024, 960, true)]
    [InlineData("juggernautXL_Lightning.safetensors", 1024, 1024, true)]
    [InlineData("juggernautXL_Lightning.safetensors", 512, 512, false)]
    [InlineData("sd_xl_base_1.0.safetensors", 1024, 1024, false)]
    [InlineData("flux1-schnell-Q4_K_S.gguf", 1024, 1024, false)]
    public void FastSdxl_MakesLargePicturesInTwoPasses(string file, int width, int height, bool twice)
    {
        using var generator = new ServerImageGenerator(ModelFile(file));

        var (w, h, second) = generator.UsualPasses(width, height);

        Assert.Equal(twice, second is not null);
        Assert.Equal((width, height), second?.SizeFor(w, h) ?? (w, h));
        if (second is not null) Assert.Null(generator.RefusesSecondPass(second, w, h));
    }

    [Theory]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, true)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 1024, false)]
    [InlineData("flux1-schnell-Q4_K_S.gguf", 512, false)]
    [InlineData("sd_xl_base_1.0.safetensors", 512, true)]
    [InlineData("sd_xl_base_1.0.safetensors", 1024, false)]
    public void ChatPictures_AreDrawnTwice_WhenSmall(string file, int side, bool twice)
    {
        using var generator = new ServerImageGenerator(ModelFile(file));
        Assert.Equal(twice, generator.UsualSecondPass(side, side).SecondPass is not null);
    }

    // A full SDXL model's square picture below 768 is first drawn at 768 (512 came out fried, 768 does not), and the second pass gives the same final size.
    [Theory]
    [InlineData("sd_xl_base_1.0.safetensors", 512, 768, 1024)]
    [InlineData("sd_xl_base_1.0.safetensors", 448, 768, 896)]
    [InlineData("sd_xl_turbo_1.0_fp16.safetensors", 512, 512, 1024)]
    public void ChatPictures_SmallFullSdxl_StartsFrom768(string file, int side, int draw, int final)
    {
        using var generator = new ServerImageGenerator(ModelFile(file));
        var (w, h, second) = generator.UsualSecondPass(side, side);
        Assert.Equal((draw, draw), (w, h));
        Assert.Equal((final, final), second!.SizeFor(w, h));
    }

    private string ModelFile(string name)
    {
        string path = Path.Combine(_folder, name);
        File.WriteAllBytes(path, new byte[16]);
        return path;
    }
}
