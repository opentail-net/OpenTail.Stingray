using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Tests.Cli;

/// <summary><c>stingray image --init-image</c>: a bad file stops the run, another size is fitted as the server's image edits do. No weights.</summary>
public sealed class InitImageTests : IDisposable
{
    private readonly string _tmp = Path.Combine(Path.GetTempPath(), "ot-init-image-" + Guid.NewGuid().ToString("N"));
    public InitImageTests() => Directory.CreateDirectory(_tmp);
    public void Dispose() { try { Directory.Delete(_tmp, true); } catch (IOException) { } }

    private string Picture(int width, int height)
    {
        var planar = new float[3 * width * height];
        Array.Fill(planar, 1f, 0, width * height); // red
        string path = Path.Combine(_tmp, $"{width}x{height}.png");
        PngWriter.Write(path, planar, width, height);
        return path;
    }

    private string Picture(int width, int height, float grey)
    {
        var planar = new float[3 * width * height];
        Array.Fill(planar, grey);
        string path = Path.Combine(_tmp, FormattableString.Invariant($"{width}x{height}-{grey}.png"));
        PngWriter.Write(path, planar, width, height);
        return path;
    }

    private static (bool Ok, int Width, int Height, float[]? Planar, string Err) Load(string? path, int width = 512, int height = 512)
    {
        var (originalOut, originalErr) = (Console.Out, Console.Error);
        var stderr = new StringWriter();
        Console.SetOut(new StringWriter());
        Console.SetError(stderr);
        try
        {
            bool ok = ImageCommand.TryLoadInitImage(path, ref width, ref height, out float[]? planar);
            return (ok, width, height, planar, stderr.ToString());
        }
        finally { Console.SetOut(originalOut); Console.SetError(originalErr); }
    }

    [Theory]
    [InlineData("v1-5-pruned-emaonly.safetensors", true)]
    [InlineData("sd_xl_turbo_1.0.safetensors", true)]
    [InlineData("flux1-schnell-Q4_K_S.gguf", false)]
    [InlineData("z-image-turbo-Q4_K.gguf", false)]
    [InlineData("flux-2-klein-4b.safetensors", true)]
    [InlineData("flux2-dev-Q4_K_S.gguf", false)]
    [InlineData("minimax_h3_image_pruned-Q4_K_M.gguf", true)]
    [InlineData("FastWan2.2-TI2V-5B-q8_0.gguf", true)]
    [InlineData("wan2.2_t2v_high_noise_14B_Q4_K_S.gguf", false)]
    [InlineData("Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", true)]
    [InlineData("Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", false)]
    [InlineData("Wan2.1-T2V-1.3B-Q4_0.gguf", false)]
    public void OnlyFamiliesThatStartFromAPicture_TakeTheOption(string file, bool reads)
    {
        string path = Path.Combine(_tmp, file);
        File.WriteAllBytes(path, new byte[16]);
        Assert.Equal(reads, ImageCommand.ReadsInitImage(path));
    }

    /// <summary>A clip that starts from a picture has the picture's shape and about as many points as asked for.</summary>
    [Theory]
    [InlineData(1024, 1024, 512, 512, 512, 512)]
    [InlineData(1920, 1080, 640, 352, 640, 352)]
    [InlineData(1920, 1080, 512, 512, 672, 384)]
    [InlineData(1080, 1920, 640, 352, 352, 640)]
    [InlineData(4000, 10, 64, 64, 1280, 32)]
    public void Clip_TakesTheShapeOfItsStartPicture(int pictureWidth, int pictureHeight, int width, int height, int expectedWidth, int expectedHeight) =>
        Assert.Equal((expectedWidth, expectedHeight), ImageCommand.SizeOfClip(pictureWidth, pictureHeight, width, height));

    [Theory]
    [InlineData("v1-5-pruned-emaonly.safetensors", true)]
    [InlineData("sd_xl_turbo_1.0.safetensors", true)]
    [InlineData("flux-2-klein-4b.safetensors", false)]
    [InlineData("hunyuan-video-t2v-720p-Q4_K_S.gguf", false)]
    [InlineData("krea2-turbo-Q4_K_M.gguf", false)]
    [InlineData("minimax_h3_image_pruned-Q4_K_M.gguf", false)]
    public void OnlySd15AndSdxl_TakeASecondPass(string file, bool takes)
    {
        string path = Path.Combine(_tmp, file);
        File.WriteAllBytes(path, new byte[16]);
        Assert.Equal(takes, ImageCommand.DrawsTwice(path));
    }

    // The options: m = --mask, i = --init-image, 2 = --second-pass, n = --control-net, h = --control-image, c = --canny, l = --lora.
    [Theory]
    [InlineData("v1-5-pruned-emaonly.safetensors", "", null)]
    [InlineData("v1-5-pruned-emaonly.safetensors", "mi", null)]
    [InlineData("v1-5-pruned-emaonly.safetensors", "nh", null)]
    [InlineData("v1-5-pruned-emaonly.safetensors", "nhc", null)]
    [InlineData("v1-5-pruned-emaonly.safetensors", "nhmi", null)]
    [InlineData("sd_xl_turbo_1.0.safetensors", "mi", null)]
    [InlineData("v1-5-pruned-emaonly.safetensors", "lminh", null)]
    [InlineData("sd_xl_turbo_1.0.safetensors", "l2", null)]
    [InlineData("v1-5-pruned-emaonly.safetensors", "m", "--mask needs")]
    [InlineData("v1-5-pruned-emaonly.safetensors", "mi2", "--second-pass does not go with --mask")]
    [InlineData("v1-5-pruned-emaonly.safetensors", "n", "needs both")]
    [InlineData("v1-5-pruned-emaonly.safetensors", "h", "needs both")]
    [InlineData("v1-5-pruned-emaonly.safetensors", "c", "--canny needs")]
    [InlineData("v1-5-pruned-emaonly.safetensors", "nh2", "--second-pass does not go with --control-net")]
    [InlineData("sd_xl_turbo_1.0.safetensors", "nh", "--control-net works with Stable Diffusion 1.5, not with sd_xl_turbo_1.0.safetensors")]
    [InlineData("flux-2-klein-4b.safetensors", "mi", "--mask works with Stable Diffusion 1.5 and SDXL, not with flux-2-klein-4b.safetensors")]
    [InlineData("z-image-turbo-Q4_K.gguf", "nh", "--control-net works with Stable Diffusion 1.5, not with z-image-turbo-Q4_K.gguf")]
    [InlineData("krea2-turbo-Q4_K_M.gguf", "l", null)]
    [InlineData("z-image-turbo-Q4_K.gguf", "l", "--lora works with Stable Diffusion 1.5, SDXL, Krea-2, MOSS-Image, Ideogram and Qwen-Image 2.1, not with z-image-turbo-Q4_K.gguf")]
    public void AddOnMaskAndControlNet_AreRefusedWhereTheyCannotWork(string file, string options, string? problem)
    {
        string model = Path.Combine(_tmp, file), net = Path.Combine(_tmp, "canny.safetensors");
        File.WriteAllBytes(model, new byte[16]);
        File.WriteAllBytes(net, new byte[16]);
        var settings = new ImageCommand.Settings
        {
            MaskImagePath = options.Contains('m') ? "mask.png" : null,
            InitImagePaths = options.Contains('i') ? ["start.png"] : null,
            SecondPassFactor = options.Contains('2') ? 2f : null,
            ControlNetPath = options.Contains('n') ? net : null,
            ControlImagePath = options.Contains('h') ? "hint.png" : null,
            Canny = options.Contains('c'),
            Loras = options.Contains('l') ? [net + ":0.8"] : null,
        };

        string? found = ImageCommand.UnusableOptions(settings, model);

        if (problem is null) Assert.Null(found);
        else Assert.Contains(problem, found, StringComparison.Ordinal);
    }

    [Fact]
    public void Check_IsRefusedWhereItCannotWork_BeforeAnythingIsDrawn()
    {
        string folder = Directory.CreateDirectory(Path.Combine(_tmp, "models", "mage-flow")).FullName, model = Path.Combine(folder, "mage_flow_turbo_bf16.safetensors");
        void Says(string? problem, ImageCommand.Settings settings)
        {
            string? found = ImageCommand.UnusableOptions(settings, model);
            if (problem is null) Assert.Null(found);
            else Assert.Contains(problem, found, StringComparison.Ordinal);
        }
        Says("--check needs a Qwen3-VL", new() { Check = true });
        File.WriteAllBytes(Path.Combine(folder, "Qwen3-VL-4B-Instruct-Q4_K_M.gguf"), []);
        Says("--check needs the mmproj file of Qwen3-VL-4B-Instruct-Q4_K_M.gguf", new() { Check = true });
        File.WriteAllBytes(Path.Combine(folder, "mmproj-Qwen3VL-4B-Instruct-F16.gguf"), []);
        Says(null, new() { Check = true });
        Says("not in an edit or a video", new() { Check = true, InitImagePaths = ["start.png"] });
        Says("--redraw-with: model not found: gone.gguf", new() { RedrawWith = "gone.gguf" });   // which switches --check on
        Says(null, new() { InitImagePaths = ["start.png"] });
    }

    [Fact]
    public void TheOtherModelOfACheck_GetsThePictureAndNotTheFirstModelsParts()
    {
        var first = new ImageCommand.Settings
        {
            ModelPath = "mage.safetensors", Prompt = "three bottles", Width = 768, Height = 512, Seed = 42, OutputPath = "a.png", Backend = "vulkan", Steps = 4, CfgScale = 3,
            QwenEncoderPath = "reader.gguf", VaePath = "vae.safetensors", Loras = ["style.safetensors"], RedrawWith = "krea.gguf",
        };
        var other = first.ForOtherModel("krea.gguf");
        Assert.Equal(("krea.gguf", "three bottles", 768, 512, 42, "a.png", "vulkan"), (other.ModelPath, other.Prompt, other.Width, other.Height, other.Seed, other.OutputPath, other.Backend));
        Assert.Equal((0, -1f, null, null, null, false), (other.Steps, other.CfgScale, other.QwenEncoderPath, other.VaePath, other.Loras, other.Checks));
    }

    [Fact]
    public void AMissingControlNetOrAddOn_IsNamed()
    {
        Assert.Contains("style.safetensors", ImageCommand.UnusableOptions(new() { Loras = [Path.Combine(_tmp, "style.safetensors:0.5")] },
            Path.Combine(_tmp, "v1-5-pruned-emaonly.safetensors")), StringComparison.Ordinal);
        Assert.Contains("gone.safetensors", ImageCommand.UnusableOptions(new() { ControlNetPath = Path.Combine(_tmp, "gone.safetensors"), ControlImagePath = "hint.png" },
            Path.Combine(_tmp, "v1-5-pruned-emaonly.safetensors")), StringComparison.Ordinal);
    }

    [Fact]
    public void Mask_IsFittedLikeThePictureItBelongsTo()
    {
        string white = Picture(800, 600, 1f);
        Assert.True(ImageCommand.TryLoadMask(new() { MaskImagePath = white }, 768, 576, out var mask));
        Assert.Equal((768, 576), (mask!.Width, mask.Height));

        Assert.Contains("must have the size", Refused(white, 512, 512), StringComparison.Ordinal);
        Assert.Contains("no white part", Refused(Picture(512, 512, 0f), 512, 512), StringComparison.Ordinal);

        static string Refused(string path, int width, int height)
        {
            var original = Console.Error;
            var stderr = new StringWriter();
            Console.SetError(stderr);
            try { Assert.False(ImageCommand.TryLoadMask(new() { MaskImagePath = path }, width, height, out _)); }
            finally { Console.SetError(original); }
            return stderr.ToString();
        }
    }

    [Fact]
    public void ControlImage_TakesTheSizeOfTheResult_AndCannyDrawsItsEdges()
    {
        string picture = Picture(800, 600, 0.5f);
        Assert.True(ImageCommand.TryLoadControlImage(new() { ControlImagePath = picture }, 512, 768, out float[]? hint));
        Assert.Equal(3 * 512 * 768, hint!.Length);
        Assert.All(hint, v => Assert.Equal(0.5f, v, 2));

        Assert.True(ImageCommand.TryLoadControlImage(new() { ControlImagePath = picture, Canny = true }, 512, 768, out hint));
        Assert.All(hint!, v => Assert.Equal(0f, v)); // one even colour has no edges
    }

    [Theory]
    [InlineData(512, 512, null, false, false, "1024x1024 at 0.25")] // Drawn from words, nothing asked: twice the size.
    [InlineData(640, 384, null, false, false, "1280x768 at 0.25")]
    [InlineData(768, 768, null, false, false, null)]                // Would be larger than 1024x1024.
    [InlineData(1024, 1024, null, false, false, null)]
    [InlineData(512, 512, null, true, false, null)]                 // A picture to start with keeps its size.
    [InlineData(512, 512, null, false, true, null)]                 // So does one for the upscaler.
    [InlineData(512, 512, 1f, false, false, null)]                  // 1 leaves it out.
    [InlineData(512, 512, 1.5f, false, false, "768x768 at 0.25")]
    [InlineData(1024, 1024, 1.5f, true, true, "1536x1536 at 0.25")] // Asked for: always.
    public void Sdxl_DrawsTwiceByDefault_UpTo512(int width, int height, float? asked, bool fromPicture, bool upscaler, string? expected)
    {
        var settings = new ImageCommand.Settings { SecondPassFactor = asked, InitImagePaths = fromPicture ? ["start.png"] : null, Upscaler = upscaler ? "esrgan.pth" : null };

        var second = settings.SecondPassForSdxl("sd_xl_turbo_1.0_fp16.safetensors", width, height);

        Assert.Equal(expected, second is null ? null : FormattableString.Invariant($"{second.SizeFor(width, height).Width}x{second.SizeFor(width, height).Height} at {second.Strength}"));
    }

    /// <summary>SeedVR2 as the upscaler works after the picture is finished, so the picture models' own pipelines must not get it; what cannot work is said before anything is drawn.</summary>
    [Theory]
    [InlineData("Krea2_turbo-Q4_K_M.gguf", null, 1f, true, null)]
    [InlineData("Krea2_turbo-Q4_K_M.gguf", 1.5f, 1f, true, null)]
    [InlineData("Krea2_turbo-Q4_K_M.gguf", 5f, 1f, true, "SeedVR2 enlarges by 1 to 4")]
    [InlineData("Krea2_turbo-Q4_K_M.gguf", null, 0.5f, true, "--upscale-blend")]
    [InlineData("Krea2_turbo-Q4_K_M.gguf", null, 1f, false, "converter beside it")]
    [InlineData("wan2.1-t2v-1.3b.safetensors", null, 1f, true, "single pictures")]
    [InlineData("seedvr2_3b_fp16.safetensors", null, 1f, true, "enlarges the picture itself")]
    public void SeedVr2_AsTheUpscaler(string model, float? enlarge, float blend, bool converter, string? problem)
    {
        string path = Path.Combine(_tmp, "seedvr2_3b_fp16.safetensors");
        File.WriteAllText(path, "");
        if (converter) File.WriteAllText(Path.Combine(_tmp, "seedvr2_ema_vae_fp16.safetensors"), "");
        var settings = new ImageCommand.Settings { Upscaler = path, Enlarge = enlarge, UpscaleBlend = blend };

        Assert.Equal((path, null), (settings.SeedVr2Path, settings.UpscalerPath));
        string? found = ImageCommand.UnusableOptions(settings, model);
        if (problem is null) Assert.Null(found); else Assert.Contains(problem, found);
        Assert.Equal((null, "RealESRGAN_x2.safetensors"), (new ImageCommand.Settings { Upscaler = "RealESRGAN_x2.safetensors" } is var other ? other.SeedVr2Path : "", other.UpscalerPath));
    }

    [Theory]
    [InlineData(null, null, 0.2f)]
    [InlineData(1.5f, null, 0.2f)]
    [InlineData(null, 0.4f, 0.4f)]
    [InlineData(1.5f, 0.4f, 0.4f)]
    public void Lightning_HasItsOwnStrength_UnlessOneIsGiven(float? factor, float? strength, float expected) =>
        Assert.Equal(expected, new ImageCommand.Settings { SecondPassFactor = factor, SecondPassStrength = strength }.SecondPassForSdxl("DreamShaperXL_Lightning.safetensors", 512, 512)?.Strength);

    [Fact]
    public void NoOption_IsNoPicture()
    {
        var r = Load(null);
        Assert.True(r.Ok);
        Assert.Null(r.Planar);
    }

    [Fact]
    public void MissingFile_IsAnErrorNamingThePath()
    {
        string missing = Path.Combine(_tmp, "no-such.png");
        var r = Load(missing);
        Assert.False(r.Ok);
        Assert.Contains("no-such.png", r.Err, StringComparison.Ordinal);
    }

    [Fact]
    public void UnreadableFile_IsAnErrorNamingThePath()
    {
        string bad = Path.Combine(_tmp, "not-a-picture.png");
        File.WriteAllText(bad, "text");
        var r = Load(bad);
        Assert.False(r.Ok);
        Assert.Contains("not-a-picture.png", r.Err, StringComparison.Ordinal);
    }

    [Fact]
    public void SameSize_IsReadAsPlanarRgb()
    {
        var r = Load(Picture(512, 512));
        Assert.True(r.Ok);
        Assert.Equal((512, 512), (r.Width, r.Height));
        Assert.Equal(3 * 512 * 512, r.Planar!.Length);
        Assert.Equal((1f, 0f, 0f), (r.Planar[0], r.Planar[512 * 512], r.Planar[2 * 512 * 512]));
    }

    [Fact]
    public void OtherSize_IsFittedAndTheOutputFollowsThePicture()
    {
        var r = Load(Picture(800, 600));
        Assert.True(r.Ok);
        Assert.Equal((768, 576), (r.Width, r.Height));
        Assert.Equal(3 * 768 * 576, r.Planar!.Length);
    }

    [Fact]
    public void TooSmallPicture_IsRefused()
    {
        var r = Load(Picture(32, 32));
        Assert.False(r.Ok);
        Assert.Contains("32x32", r.Err, StringComparison.Ordinal);
    }

    private static (bool Ok, int Width, int Height, float[][] Pictures, string Out, string Err) LoadAll(string[]? paths, int width = 512, int height = 512)
    {
        var (originalOut, originalErr) = (Console.Out, Console.Error);
        var stdout = new StringWriter();
        var stderr = new StringWriter();
        Console.SetOut(stdout);
        Console.SetError(stderr);
        try
        {
            bool ok = ImageCommand.TryLoadPictures(new() { InitImagePaths = paths }, ref width, ref height, out float[][] pictures);
            return (ok, width, height, pictures, stdout.ToString(), stderr.ToString());
        }
        finally { Console.SetOut(originalOut); Console.SetError(originalErr); }
    }

    [Fact]
    public void TwoPictures_AreAllAtTheSizeOfTheFirst_AndOnlyADifferentProportionIsNoted()
    {
        var r = LoadAll([Picture(800, 600), Picture(400, 300, 0.5f), Picture(512, 512, 0.25f)]);
        Assert.True(r.Ok);
        Assert.Equal((768, 576), (r.Width, r.Height));
        Assert.Equal(3, r.Pictures.Length);
        Assert.All(r.Pictures, p => Assert.Equal(3 * 768 * 576, p.Length));
        Assert.All(r.Pictures[1], v => Assert.Equal(0.5f, v, 2)); // same proportions: scaled, not trimmed
        Assert.Contains("512x512-0.25.png is 512x512", r.Out, StringComparison.Ordinal);
        Assert.DoesNotContain("400x300-0.5.png", r.Out, StringComparison.Ordinal);
    }

    [Fact]
    public void NoPicture_GivesNoPicturesAndKeepsTheSize()
    {
        var r = LoadAll(null);
        Assert.True(r.Ok);
        Assert.Empty(r.Pictures);
        Assert.Equal((512, 512), (r.Width, r.Height));
    }

    [Fact]
    public void MissingSecondPicture_IsAnErrorNamingThePath()
    {
        var r = LoadAll([Picture(512, 512), Path.Combine(_tmp, "gone2.png")]);
        Assert.False(r.Ok);
        Assert.Contains("gone2.png", r.Err, StringComparison.Ordinal);
    }

    [Fact]
    public void BlankFirstPath_IsAnErrorOnlyWhenAnotherPictureFollows()
    {
        Assert.True(LoadAll([""]).Ok);
        Assert.Empty(LoadAll([""]).Pictures);
        var r = LoadAll(["", Picture(512, 512)]);
        Assert.False(r.Ok);
        Assert.Contains("empty --init-image", r.Err, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("sd_xl_turbo_1.0.safetensors", true)]
    [InlineData("v1-5-pruned-emaonly.safetensors", true)]
    [InlineData("flux-2-klein-4b.safetensors", false)]
    public void TwoPictures_AreTakenOnlyByTheModelsThatEditSeveral(string file, bool refused)
    {
        string model = Path.Combine(_tmp, file);
        File.WriteAllBytes(model, new byte[16]);
        string? found = ImageCommand.UnusableOptions(new() { InitImagePaths = ["a.png", "b.png"] }, model);
        if (refused) Assert.Contains("take several pictures", found, StringComparison.Ordinal);
        else Assert.Null(found);
    }

    [Fact]
    public void RepeatedInitImage_GivesTwoPicturesOnTheCommandLine()
    {
        // Stable Diffusion 1.5 takes one picture, so its refusal shows that both --init-image were read.
        string model = Path.Combine(_tmp, "v1-5-empty.safetensors");
        File.WriteAllBytes(model, []);
        var command = (ICommand)new ImageCommand();
        int exit = 0;
        var (originalOut, originalErr) = (Console.Out, Console.Error);
        var stderr = new StringWriter();
        Console.SetOut(new StringWriter());
        Console.SetError(stderr);
        try
        {
            exit = command.Run(["-m", model, "-p", "a cat", "--device", "none", "-i", Path.Combine(_tmp, "a.png"), "-i", Path.Combine(_tmp, "b.png")],
                CancellationToken.None);
        }
        finally { Console.SetOut(originalOut); Console.SetError(originalErr); }
        Assert.Equal(1, exit);
        Assert.Contains("take several pictures", stderr.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void ImageCommand_WithAMissingInitImage_ExitsNonZero()
    {
        // Named so that it is routed to the SD 1.5 runner; the run must stop before the file is opened as a checkpoint.
        string model = Path.Combine(_tmp, "v1-5-empty.safetensors");
        File.WriteAllBytes(model, []);
        var command = (ICommand)new ImageCommand();
        int exit = 0;
        var (originalOut, originalErr) = (Console.Out, Console.Error);
        var stderr = new StringWriter();
        Console.SetOut(new StringWriter());
        Console.SetError(stderr);
        try
        {
            exit = command.Run(["-m", model, "-p", "a cat", "--device", "none", "-i", Path.Combine(_tmp, "gone.png")],
                CancellationToken.None);
        }
        finally { Console.SetOut(originalOut); Console.SetError(originalErr); }
        Assert.Equal(1, exit);
        Assert.Contains("gone.png", stderr.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public void WanHighNoiseModel_SettingsRetainTheConfiguredPath()
    {
        var settings = new ImageCommand.Settings
        {
            WanHighNoiseModelPath = @"F:\_models\video\wan2.2-a14b\HighNoise\high.gguf",
            WanHighNoiseLoraPath = @"F:\_models\video\wan2.2-a14b\NSFW-22-H-e8.safetensors:0.8",
            WanLowNoiseLoraPath = @"F:\_models\video\wan2.2-a14b\NSFW-22-L-e8.safetensors",
        };

        Assert.Equal(@"F:\_models\video\wan2.2-a14b\HighNoise\high.gguf", settings.WanHighNoiseModelPath);
        Assert.Equal(@"F:\_models\video\wan2.2-a14b\NSFW-22-H-e8.safetensors:0.8", settings.WanHighNoiseLoraPath);
        Assert.Equal(@"F:\_models\video\wan2.2-a14b\NSFW-22-L-e8.safetensors", settings.WanLowNoiseLoraPath);
        Assert.Equal(0.8f, LoraFile.Parse(settings.WanHighNoiseLoraPath!).Strength);
    }

    [Fact]
    public void WanCompanionSearch_FindsVaeInSharedDiffusionFolderFromNestedModelPath()
    {
        string modelDir = Path.Combine(_tmp, "video", "wan2.2-a14b", "LowNoise");
        string companionDir = Path.Combine(_tmp, "diffusion", "wan2.1");
        Directory.CreateDirectory(modelDir);
        Directory.CreateDirectory(companionDir);
        string vae = Path.Combine(companionDir, "Wan2.1_VAE.safetensors");
        File.WriteAllBytes(vae, []);

        Assert.Equal(vae, ImageCommand.FindForWan(modelDir, "Wan2.1_VAE.safetensors"));
    }
}
