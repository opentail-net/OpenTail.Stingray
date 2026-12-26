using System.Buffers.Binary;
using System.Text;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Krea-2, FLUX.3 Klein, Mage-Flow, MiniMax-H3-Image, MOSS-Image, Ideogram 4.6, Chroma1 and Qwen-Image 2.1 in the server: told by their files, with the reader and decoder found beside them.</summary>
public sealed class ServerImageNewerModelsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("stingray-newer-models-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(byte[] bytes, params string[] parts)
    {
        string path = Path.Combine([_dir, .. parts]);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private string Write(int bytes, params string[] parts) => Write(new byte[bytes], parts);

    private static byte[] QwenImage21File() => TinyFile("txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.img_mlp.gate_up.weight");

    /// <summary>A GGUF of one-value tensors with the names by which a model is told.</summary>
    private static byte[] TinyFile(params string[] names)
    {
        using var file = new MemoryStream();
        void Number(ulong value, int bytes)
        {
            Span<byte> all = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(all, value);
            file.Write(all[..bytes]);
        }
        Number(0x46554747, 4); Number(3, 4); Number((ulong)names.Length, 8); Number(0, 8);
        for (int i = 0; i < names.Length; i++)
        {
            Number((ulong)names[i].Length, 8); file.Write(Encoding.UTF8.GetBytes(names[i]));
            Number(1, 4); Number(1, 8); Number(0, 4); Number((ulong)i * 32, 8);   // one dimension of one, 32-bit, 32 bytes apart
        }
        file.Write(new byte[(32 - file.Length % 32) % 32 + names.Length * 32]);
        return file.ToArray();
    }

    [Theory]
    [InlineData("krea-2-turbo-Q4_K_M.gguf", "Krea-2", "qwen_image_vae.safetensors")]
    [InlineData("flux-3-image-klein-Q4_K_M.gguf", "FLUX.3 Klein", "flux2-vae.safetensors")]        // was taken for a FLUX.1
    [InlineData("mage_flow_turbo_bf16.safetensors", "Mage-Flow Turbo", "mage_flow_vae_bf16.safetensors")]
    public void ItsReaderAndDecoder_AreFoundBesideIt_OrInAnotherModelsFolder(string file, string family, string decoder)
    {
        string model = Write(100, "a-model", file);
        using var generator = new ServerImageGenerator(model);
        Assert.Equal(family, generator.FamilyName);
        string why = generator.Unsupported()!;
        Assert.Contains("Qwen3-VL-4B-Instruct-Q4_K_M.gguf", why);
        Assert.Contains(decoder, why);

        Write(10, "z-other", "Qwen3-VL-4B-Instruct-Q8_0.gguf");
        Write(4, "z-other", "Qwen3-VL-4B-Instruct.mmproj-F16.gguf");   // an eye, not a reader
        Write(5, decoder);
        Assert.Null(generator.Unsupported());
        Assert.Equal(115L, ServerImageGenerator.FootprintBytes(model));
    }

    /// <summary>The makers' own Radiance files do not have "chroma" in their names, and Radiance needs no decoder.</summary>
    [Theory]
    [InlineData("Chroma1-HD-Q4_K_M.gguf", "Chroma1 HD", false)]
    [InlineData("Chroma1-HD-Flash-Q4_K_M.gguf", "Chroma1 Flash", false)]
    [InlineData("Chroma1-Base-Q4_K_M.gguf", "Chroma1 Base", false)]
    [InlineData("latest_x0_full.gguf", "Chroma1 Radiance", true)]
    public void Chroma_FindsFlux1sFilesBesideIt(string file, string family, bool drawsPixels)
    {
        string model = Write(TinyFile("distilled_guidance_layer.in_proj.weight", drawsPixels ? "img_in_patch.weight" : "img_in.weight"), "diffusion", "chroma1", file);
        using var generator = new ServerImageGenerator(model);
        Assert.Equal(family, generator.FamilyName);
        string why = generator.Unsupported()!;
        Assert.Contains("t5xxl_fp8_e4m3fn.safetensors, tokenizer_2/tokenizer.json", why);
        Assert.Equal(!drawsPixels, why.Contains("ae.safetensors", StringComparison.Ordinal));

        Write(10, "diffusion", "t5xxl_fp8_e4m3fn.safetensors");
        Write(4, "diffusion", "tokenizer_2", "tokenizer.json");
        if (!drawsPixels) Write(5, "diffusion", "ae.safetensors");
        Assert.Null(generator.Unsupported());
    }

    [Fact]
    public async Task QwenImage21_EditsPictures_OnceItsReadersEyeIsThere()
    {
        string model = Write(QwenImage21File(), "qwen", "qwen-image-2.1-turbo-Q5_K_M.gguf");
        Write(10, "reader", "Qwen3VL-8B-Instruct-Q8_0.gguf");
        Write(5, "qwen", "qwen_image_2.1_vae_bf16.safetensors");
        using var generator = new ServerImageGenerator(model) { LoadOverride = () => new MemoryStream(), DrawOverride = (file, _) => File.WriteAllBytes(file, [7]) };
        Assert.Equal("Qwen-Image 2.1", generator.FamilyName);
        Assert.Null(generator.Unsupported());

        Task<byte[]> Edit() => generator.EditAsync("make it green", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None);
        Assert.Contains("mmproj", (await Assert.ThrowsAsync<NotSupportedException>(Edit)).Message);
        Write(1, "reader", "mmproj-Qwen3VL-8B-Instruct-F16.gguf");
        Assert.Equal([7], await Edit());
    }

    [Fact]
    public async Task H3Image_NeedsItsConnector_AndEditsPictures_OnceItsReadersEyeIsThere()
    {
        string model = Write(100, "minimax", "minimax_h3_image_pruned-Q4_K_M.gguf");
        Write(5, "minimax", "minimax_h3_image_vae_fp16.safetensors");
        Write(10, "reader", "Qwen3-VL-4B-Instruct-Q4_K_M.gguf");
        using var generator = new ServerImageGenerator(model) { LoadOverride = () => new MemoryStream(), DrawOverride = (file, _) => File.WriteAllBytes(file, [7]) };
        Assert.Equal("MiniMax-H3-Image", generator.FamilyName);
        Assert.Contains("p-h3-text-connector/diffusion_pytorch_model.safetensors", generator.Unsupported());

        Write(3, "minimax", "p-h3-text-connector", "diffusion_pytorch_model.safetensors");
        Assert.Null(generator.Unsupported());
        Assert.Equal([7], Assert.Single(await generator.GenerateAsync("a cat", null, 64, 64, 1, 1, -1, -1f, CancellationToken.None)));

        Task<byte[]> Edit() => generator.EditAsync("make it green", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None);
        Assert.Contains("MiniMax-H3-Image needs the mmproj", (await Assert.ThrowsAsync<NotSupportedException>(Edit)).Message);
        Write(1, "reader", "mmproj-Qwen3VL-4B-Instruct-F16.gguf");
        Assert.Equal([7], await Edit());
    }

    [Theory]
    [InlineData("MOSS-Image-SFT-Q4_K_M.gguf", "MOSS-Image", "Qwen3.5-9B-Q4_K_M.gguf", "8-steps", "lora.safetensors")]
    [InlineData("ideogram_4.6-Q4_K_M.gguf", "Ideogram 4.6", "Qwen3VL-8B-Instruct-Q8_0.gguf", "2-steps", "dmd2-2steps-lora.safetensors")]
    public async Task ItsAddOnForFewerSteps_IsOptional_AndFoundBesideIt(string file, string family, string reader, string folder, string addOn)
    {
        string model = Write(100, "a-model", file);
        Write(5, "flux2-vae.safetensors");
        using var generator = new ServerImageGenerator(model) { LoadOverride = () => new MemoryStream(), DrawOverride = (drawn, _) => File.WriteAllBytes(drawn, [7]) };
        Assert.Equal(family, generator.FamilyName);
        string why = generator.Unsupported()!;
        Assert.Contains(reader, why);
        Assert.DoesNotContain(folder, why);

        Write(10, "reader", reader);
        Assert.Null(generator.Unsupported());
        Assert.Equal(115L, ServerImageGenerator.FootprintBytes(model));
        Write(3, "a-model", folder, addOn);
        Assert.Equal(118L, ServerImageGenerator.FootprintBytes(model));
        Assert.Equal([7], Assert.Single(await generator.GenerateAsync("a cat", null, 256, 256, 1, 1, -1, -1f, CancellationToken.None)));
        await Assert.ThrowsAsync<NotSupportedException>(() => generator.EditAsync("make it green", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None));
    }

    [Fact]
    public async Task MageFlowEdit_NeedsItsReadersEye_AndOnlyChangesPictures()
    {
        string model = Write(100, "mage-flow", "mage_flow_edit_turbo_bf16.safetensors");
        Write(5, "mage-flow", "mage_flow_vae_bf16.safetensors");
        Write(10, "reader", "Qwen3-VL-4B-Instruct-Q4_K_M.gguf");
        using var generator = new ServerImageGenerator(model) { LoadOverride = () => new MemoryStream(), DrawOverride = (file, _) => File.WriteAllBytes(file, [7]) };
        Assert.Equal("Mage-Flow Edit Turbo", generator.FamilyName);
        Assert.Contains("mmproj*.gguf", generator.Unsupported());

        Write(1, "reader", "mmproj-Qwen3VL-4B-Instruct-F16.gguf");
        Assert.Null(generator.Unsupported());
        Assert.Equal([7], await generator.EditAsync("make it green", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None));
        Assert.Equal([7], await generator.EditAsync("picture 1 with the hat of picture 2", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None, [new byte[64 * 64 * 3]]));
        await Assert.ThrowsAsync<ArgumentException>(() => generator.EditAsync("another size", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None, [new byte[32 * 32 * 3]]));
        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => generator.GenerateAsync("a cat", null, 64, 64, 1, 1, -1, -1f, CancellationToken.None));
        Assert.Contains("/v1/images/edits", refused.Message);
    }

    [Fact]
    public async Task Sdxl_RedrawsOnePicture_AndRefusesASecond()
    {
        Write(1, "clip_tokenizer.json");
        using var generator = new ServerImageGenerator(Write(100, "sd_xl_turbo_1.0_fp16.safetensors")) { LoadOverride = () => new MemoryStream(), DrawOverride = (file, _) => File.WriteAllBytes(file, [7]) };
        Task<byte[]> Edit(params byte[][] others) => generator.EditAsync("in winter", new byte[64 * 64 * 3], 64, 64, 0.75f, 1, -1, -1f, CancellationToken.None, others);
        Assert.Equal([7], await Edit());
        Assert.Contains("one picture", (await Assert.ThrowsAsync<NotSupportedException>(() => Edit(new byte[64 * 64 * 3]))).Message);
    }

    [Fact]
    public void TheFirstQwenImage_IsRefused()   // other tensors
    {
        using var generator = new ServerImageGenerator(Write(1, "qwen-image-2512-Q3_K_S.gguf"));
        Assert.Null(generator.FamilyName);
        Assert.Contains("Qwen-Image 2.1", generator.Unsupported());
    }
}
