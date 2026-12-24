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
    public void OnlyFamiliesThatStartFromAPicture_TakeTheOption(string file, bool reads)
    {
        string path = Path.Combine(_tmp, file);
        File.WriteAllBytes(path, new byte[16]);
        Assert.Equal(reads, ImageCommand.ReadsInitImage(path));
    }

    [Theory]
    [InlineData("v1-5-pruned-emaonly.safetensors", true)]
    [InlineData("sd_xl_turbo_1.0.safetensors", true)]
    [InlineData("flux-2-klein-4b.safetensors", false)]
    [InlineData("hunyuan-video-t2v-720p-Q4_K_S.gguf", false)]
    [InlineData("krea2-turbo-Q4_K_M.gguf", false)]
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
    [InlineData("z-image-turbo-Q4_K.gguf", "l", "--lora works with Stable Diffusion 1.5, SDXL and Krea-2, not with z-image-turbo-Q4_K.gguf")]
    public void AddOnMaskAndControlNet_AreRefusedWhereTheyCannotWork(string file, string options, string? problem)
    {
        string model = Path.Combine(_tmp, file), net = Path.Combine(_tmp, "canny.safetensors");
        File.WriteAllBytes(model, new byte[16]);
        File.WriteAllBytes(net, new byte[16]);
        var settings = new ImageCommand.Settings
        {
            MaskImagePath = options.Contains('m') ? "mask.png" : null,
            InitImagePath = options.Contains('i') ? "start.png" : null,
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
        var settings = new ImageCommand.Settings { SecondPassFactor = asked, InitImagePath = fromPicture ? "start.png" : null, UpscalerPath = upscaler ? "esrgan.pth" : null };

        var second = settings.SecondPassForSdxl("sd_xl_turbo_1.0_fp16.safetensors", width, height);

        Assert.Equal(expected, second is null ? null : FormattableString.Invariant($"{second.SizeFor(width, height).Width}x{second.SizeFor(width, height).Height} at {second.Strength}"));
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
}
