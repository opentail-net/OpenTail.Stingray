using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Wan;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The clip decoder with small made-up weights, in the shape of Wan 2.2 (shortcuts) and Wan 2.1 (without them).</summary>
public sealed class WanClipDecoderTests
{
    private const int Latent = 8, First = 16, Height = 3, Width = 5;

    private static WanConverterOnDevice.Stage[] Stages(bool shortcuts) =>
    [
        new(["a.0", "a.1"], First, First, "a.up", First, shortcuts ? 2 : 0, "a.time"),
        new(["b.0", "b.1"], First, First, "b.up", First, shortcuts ? 2 : 0, "b.time"),
        new(["c.0", "c.1"], First, 8, "c.up", 8, shortcuts ? 1 : 0),
        new(["d.0", "d.1"], 8, 4, null, 4, 0),
    ];

    private static WanConverterOnDeviceTests.Weights Weights(bool shortcuts)
    {
        var weights = new WanConverterOnDeviceTests.Weights();
        weights.Start(Latent, First, 27);
        foreach (var stage in Stages(shortcuts))
        {
            weights.Block(stage.Blocks[0], stage.InChannels, stage.Channels, 27);
            weights.Block(stage.Blocks[1], stage.Channels, stage.Channels, 27);
            if (stage.Resample is not null) weights.Conv(stage.Resample, stage.Channels, stage.ResampledChannels, 9);
            if (stage.TimeConv is not null) weights.Conv(stage.TimeConv, stage.Channels, 2 * stage.Channels, 3);
        }
        weights.Add("decoder.head.0.gamma", 4, 1f);
        weights.Conv("decoder.head.2", 4, 3, 27);
        return weights;
    }

    private static List<float[]> Decode<T>(IWanClipLayers<T> layers, bool shortcuts, params float[][] frames) where T : class
    {
        var pictures = new List<float[]>();
        using var decoder = new WanClipDecoder<T>(layers, Latent, First, Stages(shortcuts), 3);
        foreach (var frame in frames) decoder.Next(frame, Height, Width, pictures.Add);
        return pictures;
    }

    [Fact]
    public void Squares_GoThereAndBack()
    {
        var picture = WanConverterOnDeviceTests.Values(3 * 6 * 10, 1);
        var squares = WanVaeDecoder3D.ToSquares(picture, 6, 10);
        Assert.Equal(picture[1 * 10 + 0], squares[1 * 3 * 5]); // down before across
        Assert.Equal(picture, WanVaeDecoder3D.FromSquares(squares, 6, 10));
    }

    private static float[] Frame(int seed) => WanConverterOnDeviceTests.Values(Latent * Height * Width, seed);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void GraphicsDevice_MatchesTheProcessor(bool shortcuts)
    {
        using var vk = WanConverterOnDeviceTests.Device();
        using var weights = Weights(shortcuts);
        float[][] frames = [Frame(1), Frame(2), Frame(3), Frame(4)];
        var want = Decode(new WanClipLayersOnProcessor(weights, keepWeights: true), shortcuts, frames);
        var got = Decode(new WanClipLayersOnDevice(weights, vk), shortcuts, frames);

        Assert.Equal(WanVaeDecoder3D.PicturesOf(4), want.Count);
        Assert.Equal(want.Count, got.Count);
        for (int i = 0; i < want.Count; i++)
        {
            Assert.Equal(3 * 64 * Height * Width, want[i].Length);
            double error = WanConverterOnDeviceTests.RelativeError(want[i], got[i]);
            Assert.True(error < 1e-2, $"picture {i}: relative error {error:E2}"); // the device's quicker convolutions
        }
    }

    [Fact]
    public void Pictures_FollowFromTheOnesBefore_NotFromTheOnesAfter()
    {
        using var weights = Weights(shortcuts: true);
        List<float[]> Run(params float[][] frames) => Decode(new WanClipLayersOnProcessor(weights, keepWeights: true), true, frames);
        var clip = Run(Frame(1), Frame(2), Frame(3));

        Assert.Equal(clip[0], Assert.Single(Run(Frame(1))));
        Assert.Equal(clip[4], Run(Frame(1), Frame(2), Frame(9))[4]);
        Assert.NotEqual(clip[8], Run(Frame(9), Frame(2), Frame(3))[8]);
    }

    /// <summary>The weights are read afresh for a single picture and kept for a clip.</summary>
    [Fact]
    public void KeepingTheWeights_ChangesNothing()
    {
        using var weights = Weights(shortcuts: false);
        float[][] frames = [Frame(1), Frame(2), Frame(3)];
        Assert.Equal(Decode(new WanClipLayersOnProcessor(weights, keepWeights: true), false, frames), Decode(new WanClipLayersOnProcessor(weights, keepWeights: false), false, frames));
    }
}

/// <summary>
/// The real converters against diffusers 0.40.0 (AutoencoderKLWan) in 32 bits: 13 pictures of 160x96 of a fox, encoded and decoded there (2026-12-27); pictures 0, 1, 5 and 12 before clamping.
/// </summary>
public sealed class WanClipDecoderRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private const int Height = 96, Width = 160, Frames = 4;
    private static readonly int[] s_pictures = [0, 1, 5, 12];

    internal static byte[] Golden(string name) => File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/WanConverterGolden/" + name)!);

    internal static SafetensorsLoader Open(string tag)
    {
        string file = tag == "wan21" ? "diffusion/wan2.1/Wan2.1_VAE.safetensors" : "video/wan2.2-5b/wan2.2_vae.safetensors";
        var path = AudioTestPaths.FindModelFile(file) ?? (File.Exists(Path.Combine(@"F:\_models", file)) ? Path.Combine(@"F:\_models", file) : null);
        Assert.SkipUnless(path is not null, $"{file} is not on this PC");
        return SafetensorsLoader.Open(path!);
    }

    [Theory]
    [InlineData("wan21", false)]
    [InlineData("wan21", true)]
    [InlineData("wan22", false)]
    [InlineData("wan22", true)]
    public void Clip_MatchesTheMakersCode(string tag, bool onDevice)
    {
        using var device = onDevice ? WanConverterOnDeviceTests.Device() : null;
        using var weights = Open(tag);
        using var decoder = new WanVaeDecoder3D(weights, device);
        var halves = MemoryMarshal.Cast<byte, Half>(Golden(tag + "_pictures.f16"));
        var want = new float[halves.Length];
        TensorPrimitives.ConvertToSingle(halves, want);

        var watch = Stopwatch.StartNew();
        var pictures = decoder.Decode(MemoryMarshal.Cast<byte, float>(Golden(tag + "_latent.f32")).ToArray(), Frames, Height / decoder.SpatialScale, Width / decoder.SpatialScale);
        double seconds = watch.Elapsed.TotalSeconds, most = 0;

        Assert.Equal(13, pictures.Count);
        for (int i = 0; i < s_pictures.Length; i++)
        {
            var picture = pictures[s_pictures[i]];
            Assert.Equal(3 * Height * Width, picture.Length);
            for (int j = 0; j < picture.Length; j++) most = Math.Max(most, Math.Abs(picture[j] - Math.Clamp((want[i * picture.Length + j] + 1f) / 2f, 0f, 1f)) * 255);
        }
        output.WriteLine($"{seconds:F1} s, at most {most:F4} of 255 off");
        // The reference is stored in half precision: up to 0.06. The device adds up a clip's convolutions partly in half precision, which video coding outweighs.
        Assert.True(most < (onDevice ? 1.2 : 0.08), $"{most:F4} of 255 off");
    }

    /// <summary>The picture that a clip starts from: the first of the 13, encoded alone.</summary>
    [Fact]
    public void StartPicture_MatchesTheMakersCode()
    {
        using var weights = Open("wan22");
        float[] picture = [.. Golden("picture.u8").Select(value => value / 255f)];
        var got = new WanPictureEncoder(weights).Encode(picture, Height, Width);

        var clip = MemoryMarshal.Cast<byte, float>(Golden("wan22_latent.f32"));
        const int Places = Height * Width / 256;
        var want = new float[48 * Places];
        for (int c = 0; c < 48; c++) clip.Slice(c * Frames * Places, Places).CopyTo(want.AsSpan(c * Places));
        double error = WanConverterOnDeviceTests.RelativeError(want, got);
        output.WriteLine($"relative error {error:E2}");
        Assert.True(error < 1e-4, $"relative error {error:E2}");
    }
}
