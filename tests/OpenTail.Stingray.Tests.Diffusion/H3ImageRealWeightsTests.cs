using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.MiniMaxH3Image;
using OpenTail.Stingray.Diffusion.QwenImage21;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vision;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// MiniMax-H3-Image with its real files, against stable-diffusion.cpp (checkout 0a45f1e, Vulkan with GGML_VK_DISABLE_F16=1, the same Q4_K_M files):
/// "a red apple on a wooden table", 256x256, seed 42, six steps, and an edit of the picture that came of it.
/// </summary>
public sealed class H3ImageRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private const string Prompt = "a red apple on a wooden table", EditPrompt = "Edit <Picture 1>. Make the apple green.";
    private const int Cells = 16;

    private static string Require(string name)
    {
        var path = AudioTestPaths.FindModelFile(name);
        Assert.SkipUnless(path is not null, $"{name} is not on this PC");
        return path!;
    }

    private static string GoldenPath(string name) => AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/H3ImageSdCppGolden/" + name)!;

    private static float[] Golden(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(GoldenPath(name))).ToArray();

    private static double Distance(float[] ours, float[] reference) =>
        Math.Sqrt(ours.Zip(reference, (a, b) => (double)(a - b) * (a - b)).Sum() / reference.Sum(v => (double)v * v));

    /// <summary>The reader and the connector. Both programs read a Q4_K_M file with their own rounding, so the states are close and not equal.</summary>
    [Fact]
    public void PromptStates_MatchTheReference()
    {
        string encoder = Require("Qwen3-VL-4B-Instruct-Q4_K_M.gguf"), transformer = Require("minimax_h3_image_pruned-Q4_K_M.gguf");
        string connector = Path.Combine(Path.GetDirectoryName(transformer)!, "p-h3-text-connector", "diffusion_pytorch_model.safetensors");
        Assert.SkipUnless(File.Exists(connector), "the text connector is not on this PC");

        float[] reference = Golden("cond.f32"), states = H3ImageTextConditioning.Encode(encoder, connector, Prompt).States;
        Assert.Equal(reference.Length, states.Length);
        const int width = 5120;
        double worst = 1;
        for (int i = 0; i < states.Length / width; i++)
        {
            float cosine = TensorPrimitives.CosineSimilarity<float>(states.AsSpan(i * width, width), reference.AsSpan(i * width, width));
            output.WriteLine($"token {i}: cosine {cosine:F6}");
            worst = Math.Min(worst, cosine);
        }
        output.WriteLine($"relative L2 {Distance(states, reference):F4}");
        Assert.True(worst > 0.99, $"cosine {worst:F6}");
    }

    /// <summary>The first step from the reference's noise and prompt states.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OneStep_MatchesTheReference(bool onTheChip)
    {
        string path = Require("minimax_h3_image_pruned-Q4_K_M.gguf");
        float[] noise = Golden("noise.f32"), after = Golden("latent_1step.f32"), sigmas = H3ImageModel.Sigmas();
        float[] reference = [.. noise.Zip(after, (n, l) => (l - n) / (sigmas[1] - sigmas[0]))];

        using var weights = GgufWeightLoader.Open(path);
        using var device = onTheChip ? new VulkanBackend() : null;
        using var model = new H3ImageModel(weights, device);
        Assert.Equal(onTheChip, model.RunsOnDevice);
        var watch = Stopwatch.StartNew();
        var context = model.ProjectText(Golden("cond.f32"));
        double prompt = watch.Elapsed.TotalSeconds;
        var velocity = model.Forward(noise, Cells, Cells, sigmas[0], sigmas[1], context);
        double first = watch.Elapsed.TotalSeconds - prompt;
        double distance = Distance(velocity, reference);
        output.WriteLine($"{(onTheChip ? "chip" : "processor")}: prompt {prompt:F1} s, step with loading {first:F1} s, relative L2 {distance:F4}, cosine {TensorPrimitives.CosineSimilarity<float>(velocity, reference):F6}");
        Assert.True(distance < 0.02, $"relative L2 {distance:F4}");
    }

    /// <summary>The converter from picture to latent. The reference's is the same picture at the converter's own estimate, without the draw around it.</summary>
    [Fact]
    public void Encoder_MatchesTheReference()
    {
        using var weights = SafetensorsLoader.Open(Require("minimax_h3_image_vae_fp16.safetensors"));
        var picture = Picture();
        var watch = Stopwatch.StartNew();
        var (mean, spread) = new H3ImageEncoder(weights).Estimate(picture, Cells, Cells);
        double distance = Distance(mean, Golden("edit_given.f32"));
        output.WriteLine($"{watch.Elapsed.TotalSeconds:F1} s, relative L2 {distance:F4}, unsure of each value by {spread.Average():F4} on average");
        Assert.True(distance < 0.01, $"relative L2 {distance:F4}");
    }

    /// <summary>The first step of an edit, from the picture and the words on: the reader's eye, the reader, the connector, and the transformer with the given picture's rows.</summary>
    [Fact]
    public void OneEditStep_MatchesTheReference()
    {
        string encoder = Require("Qwen3-VL-4B-Instruct-Q4_K_M.gguf"), eye = Require("mmproj-Qwen3VL-4B-Instruct-F16.gguf"), transformer = Require("minimax_h3_image_pruned-Q4_K_M.gguf");
        const int side = Cells * H3ImageDecoder.PixelsPerCell;
        var sights = QwenImage21TextConditioning.Look(eye, [Picture()], side, side);
        var (states, seen) = H3ImageTextConditioning.Encode(encoder, H3ImagePipeline.Connector(transformer)!, EditPrompt, sights);

        float[] noise = Golden("noise.f32"), after = Golden("edit_latent_1step.f32"), sigmas = H3ImageModel.Sigmas();
        float[] reference = [.. noise.Zip(after, (n, l) => (l - n) / (sigmas[1] - sigmas[0]))];
        using var weights = GgufWeightLoader.Open(transformer);
        using var device = new VulkanBackend();
        using var model = new H3ImageModel(weights, device);
        var velocity = model.Forward(noise, Cells, Cells, sigmas[0], sigmas[1], model.ProjectText(states), [new(Golden("edit_given.f32"), Cells, Cells)], seen);
        double distance = Distance(velocity, reference);
        output.WriteLine($"relative L2 {distance:F4}, cosine {TensorPrimitives.CosineSimilarity<float>(velocity, reference):F6}");
        Assert.True(distance < 0.05, $"relative L2 {distance:F4}");
    }

    /// <summary>The reference's own picture of the apple, which it was then given to change.</summary>
    private static float[] Picture()
    {
        byte[] rgb = ImageIO.LoadRgb(GoldenPath("picture.png"), out int width, out int height);
        int area = width * height;
        return [.. Enumerable.Range(0, 3 * area).Select(i => rgb[i % area * 3 + i / area] / 255f)];
    }

    /// <summary>The picture converter, with the reference's last latent.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Decoder_MatchesTheReference(bool onTheChip)
    {
        string path = Require("minimax_h3_image_vae_fp16.safetensors");
        byte[] reference = ImageIO.LoadRgb(GoldenPath("picture.png"), out int width, out int height);

        using var weights = SafetensorsLoader.Open(path);
        using var device = onTheChip ? new VulkanBackend() : null;
        using var decoder = new H3ImageDecoder(weights, device);
        var watch = Stopwatch.StartNew();
        var picture = decoder.Decode(Golden("latent.f32"), Cells, Cells);
        int area = width * height;
        double off = Enumerable.Range(0, 3 * area).Average(i => Math.Abs(picture[i / 3 + i % 3 * area] * 255 - reference[i]));
        output.WriteLine($"{(onTheChip ? "chip" : "processor")}: {watch.Elapsed.TotalSeconds:F1} s, {off:F3} of 255 off on average");
        Assert.True(off < 1, $"{off:F3} of 255 off on average");
    }
}
