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
