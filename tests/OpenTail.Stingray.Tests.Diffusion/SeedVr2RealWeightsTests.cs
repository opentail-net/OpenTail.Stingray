using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.SeedVr2;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vision;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// SeedVR2 3B with its real files, against stable-diffusion.cpp (checkout 0a45f1e, Vulkan with GGML_VK_DISABLE_F16=1, the same files):
/// a face of 176x176 that this engine drew, made twice as large, seed 42.
/// </summary>
public sealed class SeedVr2RealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private const int Side = 176, Large = 2 * Side, Places = Large / SeedVr2Converter.PixelsPerPlace;

    private static SafetensorsLoader OpenFile(string name)
    {
        var path = AudioTestPaths.FindModelFile(name);
        Assert.SkipUnless(path is not null, $"{name} is not on this PC");
        return SafetensorsLoader.Open(path!);
    }

    private static string Data(string name) => AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/SeedVr2SdCppGolden/" + name)!;

    private static float[] Golden(string name)
    {
        var halves = MemoryMarshal.Cast<byte, Half>(File.ReadAllBytes(Data(name + ".f16")));
        var values = new float[halves.Length];
        TensorPrimitives.ConvertToSingle(halves, values);
        return values;
    }

    /// <summary>[3, side, side], from 0 to 1.</summary>
    private static float[] Picture(string name, int side)
    {
        byte[] rgb = ImageIO.LoadRgb(Data(name), out int width, out int height);
        Assert.Equal((side, side), (width, height));
        var planes = new float[3 * side * side];
        for (int i = 0; i < side * side; i++)
            for (int c = 0; c < 3; c++) planes[c * side * side + i] = rgb[3 * i + c] / 255f;
        return planes;
    }

    /// <summary>
    /// The reference enlarges by torch's plain bicubic rule, a little sharper than ours, and the converter reads that difference (0.6%) as one of 9%.
    /// So the converter is checked with the reference's own pixels.
    /// </summary>
    private static float[] TwiceAsLarge(float[] picture)
    {
        ReadOnlySpan<float> near = [-0.03515625f, 0.26171875f, 0.87890625f, -0.10546875f];
        var large = new float[3 * Large * Large];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < Large; y++)
                for (int x = 0; x < Large; x++)
                {
                    float sum = 0;
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            // An even place lies a quarter before its source pixel, an odd one a quarter after it.
                            int row = Math.Clamp((y + 1) / 2 - 2 + i, 0, Side - 1), column = Math.Clamp((x + 1) / 2 - 2 + j, 0, Side - 1);
                            sum += near[y % 2 == 0 ? i : 3 - i] * near[x % 2 == 0 ? j : 3 - j] * picture[(c * Side + row) * Side + column];
                        }
                    large[(c * Large + y) * Large + x] = Math.Clamp(sum, 0f, 1f);
                }
        return large;
    }

    private static double Distance(ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        Assert.Equal(reference.Length, ours.Length);
        double off = 0, all = 0;
        for (int i = 0; i < ours.Length; i++) (off, all) = (off + ((double)ours[i] - reference[i]) * (ours[i] - reference[i]), all + (double)reference[i] * reference[i]);
        return Math.Sqrt(off / all);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Converter_MatchesTheReference_BothWays(bool onTheChip)
    {
        using var file = OpenFile("seedvr2_ema_vae_fp16.safetensors");
        using var device = onTheChip ? new VulkanBackend() : null;
        var plain = TwiceAsLarge(Picture("source.png", Side));
        var watch = Stopwatch.StartNew();
        double read = Distance(SeedVr2Converter.Encode(file, plain, Large, Large, device), Golden("given"));
        double reading = watch.Elapsed.TotalSeconds;
        var picture = SeedVr2Converter.Decode(file, Golden("latent"), Places, Places, device);
        TensorPrimitives.Clamp(picture, 0f, 1f, picture);
        double made = Distance(picture, Picture("picture.png", Large));
        output.WriteLine($"{(onTheChip ? "chip" : "processor")}: in {reading:F1} s, off by {read:F4}; out {watch.Elapsed.TotalSeconds - reading:F1} s, off by {made:F4}");
        Assert.True(read < 0.02 && made < 0.01, $"{read:F4} and {made:F4}");
    }

    /// <summary>The one step from noise to a picture, from the reference's noise and small picture.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheStep_MatchesTheReference(bool onTheChip)
    {
        using var weights = OpenFile("seedvr2_3b_fp16.safetensors");
        using var device = onTheChip ? new VulkanBackend() : null;
        using var model = new SeedVr2Model(weights, device);
        Assert.Equal(onTheChip, model.RunsOnDevice);
        var noise = Golden("noise");
        var watch = Stopwatch.StartNew();
        var latent = new float[noise.Length];
        TensorPrimitives.Subtract(noise, model.Forward(noise, Golden("given"), Places, Places, sigma: 1f), latent);
        double distance = Distance(latent, Golden("latent"));
        output.WriteLine($"{(onTheChip ? "chip" : "processor")}: {watch.Elapsed.TotalSeconds:F1} s, off by {distance:F4}");
        Assert.True(distance < 0.02, $"{distance:F4}");
    }
}
