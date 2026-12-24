using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.MageFlow;
using OpenTail.Stingray.Diffusion.QwenImage;
using OpenTail.Stingray.Vision;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Mage-Flow with its real files.</summary>
public sealed class MageFlowRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private static string Require(string name)
    {
        var path = OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(name);
        Assert.SkipUnless(path is not null, $"{name} is not on this PC");
        return path!;
    }

    /// <summary>A photo as [3, height, width] from 0 to 1.</summary>
    private static float[] Photo(string path, out int width, out int height)
    {
        byte[] rgb = ImageIO.LoadRgb(path, out width, out height);
        int area = width * height;
        return [.. Enumerable.Range(0, 3 * area).Select(i => rgb[i % area * 3 + i / area] / 255f)];
    }

    private static double Likeness(float[] a, float[] b) => -10 * Math.Log10(a.Zip(b, (x, y) => (double)(x - y) * (x - y)).Average());

    /// <summary>A photo to 128 numbers per 16x16 pixels and back. Neither way reads the other's weights, so both must be right for this.</summary>
    [Fact]
    public void Converter_GivesThePhotoBack()
    {
        string vae = Require("mage_flow_vae_bf16.safetensors");
        string photo = OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel("docs/diffusion-samples/compare/fisherman-flux1-schnell.jpg")!;
        var picture = Photo(photo, out int width, out int height);
        int h = height / MageVae.PixelsPerCell, w = width / MageVae.PixelsPerCell;

        using var file = SafetensorsLoader.Open(vae);
        var converter = new MageVae(file);
        var watch = Stopwatch.StartNew();
        var latent = converter.Encode(picture, h, w);
        double encoded = watch.Elapsed.TotalSeconds;
        var back = converter.Decode(latent, h, w);
        double likeness = Likeness(picture, back);
        output.WriteLine($"encode {encoded:F2} s, decode {watch.Elapsed.TotalSeconds - encoded:F2} s, {likeness:F1} dB, latent mean {latent.Average():F3}, deviation {Math.Sqrt(latent.Average(v => v * v)):F3}");
        if (Environment.GetEnvironmentVariable("STINGRAY_MAGEFLOW_KEEP") is { Length: > 0 } keep) PngWriter.Write(keep, back, width, height);
        Assert.True(likeness > 28, $"{likeness:F1} dB");
    }
}
