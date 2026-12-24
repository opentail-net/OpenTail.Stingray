using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.QwenImage21;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Changing a picture with Qwen-Image 2.1 Turbo against stable-diffusion.cpp (addada6, built on this machine with a few lines that write out the values its
/// <c>QwenImage21Runner::compute</c> is given and returns; transformer and converter on Vulkan, prompt encoder on the processor).
/// Fixture (<c>TestData/QwenImage21EditGolden</c>): a 256x256 apple, "Change the red apple to a green apple and keep everything else the same", seed 42.
/// given0 is the picture's latent [64, 16, 16], words the prompt states [28, 4096] without the 64 that stand for the picture, x0/v0 and x7/v7 the
/// latent and the velocity of the first and the last of the eight steps, and result.png the picture it made of them. On 2026-12-24 the cosines were 0.99983 (latent), 0.99936 (words, no worse
/// after the picture than before it) and 0.99992 (steps, on the processor and on the graphics chip).
/// </summary>
public sealed class QwenImage21EditSdCppParityTests(ITestOutputHelper output) : HeavyTestBase
{
    private const string Prompt = "Change the red apple to a green apple and keep everything else the same";
    private const int Side = 256, Latent = Side / 16, Before = 8, Places = 64, Width = 4096;

    private static string Fixture(string file)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string path = Path.Combine(dir.FullName, "tests", "OpenTail.Stingray.Tests.Diffusion", "TestData", "QwenImage21EditGolden", file);
            if (File.Exists(path)) return path;
        }
        throw new FileNotFoundException(file);
    }

    private static float[] Values(string name) =>
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Fixture(name + ".f32"))).ToArray();

    private static string Require(string folder, string file)
    {
        string? path = AudioTestPaths.FindModelFile(file) ?? AudioTestPaths.FindModelFile($"diffusion/{folder}/{file}");
        Assert.SkipUnless(path is not null, $"{file} not found in any _models folder");
        return path!;
    }

    private static float[] Picture(string file)
    {
        byte[] rgb = ImageIO.LoadRgb(Fixture(file), out int width, out int height);
        Assert.Equal((Side, Side), (width, height));
        var planar = new float[rgb.Length];
        for (int i = 0; i < rgb.Length; i++) planar[i % 3 * Side * Side + i / 3] = rgb[i] / 255f;
        return planar;
    }

    private void Same(string what, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, double least)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, a = 0, b = 0, off = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i], g = actual[i];
            (dot, a, b, off) = (dot + e * g, a + e * e, b + g * g, off + (e - g) * (e - g));
        }
        double cosine = dot / Math.Sqrt(a * b);
        output.WriteLine($"{what}: cosine {cosine:F6}, relative difference {Math.Sqrt(off / a):F4}");
        Assert.True(cosine > least, $"{what}: cosine {cosine:F6}, expected more than {least}");
    }

    [Fact]
    public void ThePicturesLatent()
    {
        using var file = SafetensorsLoader.Open(Require("qwen-image-2.1-aux", "qwen_image_2.1_vae_bf16.safetensors"));
        Same("latent", Values("given0"), new QwenImage21VaeEncoder(file).Encode(Picture("picture.png"), Side, Side), 0.999);
    }

    [Fact]
    public void ThePromptsWords_AfterLookingAtThePicture("picture.png")
    {
        string encoder = Require("qwen3-vl-8b-gguf", "Qwen3VL-8B-Instruct-Q8_0.gguf"), eye = Require("qwen3-vl-8b-gguf", "mmproj-Qwen3VL-8B-Instruct-F16.gguf");
        var sights = QwenImage21TextConditioning.Look(eye, [Picture("picture.png")], Side, Side);
        Assert.Equal(Places, sights[0].Tokens);

        var (embeds, starts) = QwenImage21TextConditioning.Encode(encoder, sights, Prompt)[0];

        Assert.Equal(Before, starts[0]);
        float[] words = Values("words"), ours = [.. embeds[..(starts[0] * Width)], .. embeds[((starts[0] + Places) * Width)..]];
        for (int at = 0; at < words.Length; at += Width)
            Same($"word {at / Width}", words.AsSpan(at, Width), ours.AsSpan(at, Width), 0.997);
        Same("words", words, ours, 0.999);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheFinishedPicture(bool onDevice)
    {
        string path = Require("qwen-image-2.1-aux", "qwen_image_2.1_vae_bf16.safetensors");
        float[] latent = Values("x7"), velocity = Values("v7");
        float delta = QwenImage21Pipeline.TurboSigmas[8] - QwenImage21Pipeline.TurboSigmas[7];
        for (int i = 0; i < latent.Length; i++) latent[i] += delta * velocity[i];
        using var device = onDevice ? new OpenTail.Stingray.Vulkan.VulkanBackend() : null;
        using var file = SafetensorsLoader.Open(path);

        var picture = QwenImage21Pipeline.OverWhite(new QwenImage21VaeDecoder(file, device: device).Decode(latent, Latent, Latent));

        Same("picture", Picture("result.png"), picture, 0.9999);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheFirstAndTheLastStep(bool onDevice)
    {
        string file = Require("qwen-image-2.1-turbo-gguf", "qwen-image-2.1-turbo-Q4_K_M.gguf");
        using var device = onDevice ? new OpenTail.Stingray.Vulkan.VulkanBackend() : null;
        using var weights = GgufWeightLoader.Open(file);
        using var model = new QwenImage21Model(weights, device: device);
        Assert.Equal(onDevice, model.RunsOnDevice);
        // Before the picture: <|im_start|>, user, a new line, <, image, 1, >, <|vision_start|>.
        float[] words = Values("words");
        float[] states = [.. words[..(Before * Width)], .. new float[Places * Width], .. words[(Before * Width)..]];

        var prompt = model.ReadPrompt(states, [new QwenImage21Picture(Before, Values("given0"), Latent, Latent)]);

        Same("first step", Values("v0"), model.Forward(Values("x0"), Latent, Latent, QwenImage21Pipeline.TurboSigmas[0], prompt), 0.999);
        Same("last step", Values("v7"), model.Forward(Values("x7"), Latent, Latent, QwenImage21Pipeline.TurboSigmas[7], prompt), 0.999);
    }
}
