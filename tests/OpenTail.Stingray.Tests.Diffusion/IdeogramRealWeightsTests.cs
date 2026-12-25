using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Diffusion.Ideogram;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vision;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Ideogram 4.6 with its real files, against stable-diffusion.cpp (checkout 0a45f1e, Vulkan with GGML_VK_DISABLE_F16=1, the same Q4_K_M and Q8_0 files):
/// "a red apple on a wooden table", 256x256, seed 42, one step from noise.
/// </summary>
public sealed class IdeogramRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private const string Prompt = "a red apple on a wooden table";
    private const int Cells = 16;

    private static string Require(string name)
    {
        var path = AudioTestPaths.FindModelFile(name);
        Assert.SkipUnless(path is not null, $"{name} is not on this PC");
        return path!;
    }

    private static float[] Golden(string name)
    {
        var halves = MemoryMarshal.Cast<byte, Half>(File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/IdeogramSdCppGolden/" + name + ".f16")!));
        var values = new float[halves.Length];
        TensorPrimitives.ConvertToSingle(halves, values);
        return values;
    }

    /// <summary>The reference keeps a picture as planes in FLUX.2's order, with this model's scaling; ours are tokens in this model's order.</summary>
    private static float[] GoldenTokens(string name)
    {
        const int depth = IdeogramLatent.Channels;
        var rows = DiffusionOps.Transpose(Golden(name), depth, Cells * Cells);
        var tokens = new float[rows.Length];
        for (int i = 0; i < rows.Length; i++) tokens[i / depth * depth + IdeogramLatent.Place(i % depth)] = rows[i];
        return tokens;
    }

    private static double Distance(ReadOnlySpan<float> ours, ReadOnlySpan<float> reference)
    {
        double off = 0, all = 0;
        for (int i = 0; i < ours.Length; i++) (off, all) = (off + ((double)ours[i] - reference[i]) * (ours[i] - reference[i]), all + (double)reference[i] * reference[i]);
        return Math.Sqrt(off / all);
    }

    [Fact]
    public void PromptStates_MatchTheReference()
    {
        var watch = Stopwatch.StartNew();
        var ours = IdeogramTextConditioning.Encode(Require("Qwen3VL-8B-Instruct-Q8_0.gguf"), Prompt);
        output.WriteLine($"{watch.Elapsed.TotalSeconds:F1} s with loading");
        var reference = Golden("cond");
        Assert.Equal(reference.Length, ours.Length);
        const int width = 4096, layers = IdeogramModel.PromptLayers;
        double worst = 1;
        for (int layer = 0; layer < layers; layer++)
        {
            double least = 1;
            for (int at = layer * width; at < ours.Length; at += layers * width)
                least = Math.Min(least, TensorPrimitives.CosineSimilarity<float>(ours.AsSpan(at, width), reference.AsSpan(at, width)));
            output.WriteLine($"layer {layer}: lowest cosine of a token {least:F6}");
            worst = Math.Min(worst, least);
        }
        output.WriteLine($"relative L2 {Distance(ours, reference):F4}");
        Assert.True(worst > 0.99, $"cosine {worst:F6}");
    }

    /// <summary>The first step from the reference's noise and prompt states.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OneStep_MatchesTheReference(bool onTheChip)
    {
        using var weights = GgufWeightLoader.Open(Require("ideogram_4.6-Q4_K_M.gguf"));
        using var device = onTheChip ? new VulkanBackend() : null;
        using var model = new IdeogramModel(weights, device);
        Assert.Equal(onTheChip, model.RunsOnDevice);
        var watch = Stopwatch.StartNew();
        var context = model.ProjectText(Golden("cond"));
        double prompt = watch.Elapsed.TotalSeconds;
        var ours = model.Forward(GoldenTokens("noise"), Cells, Cells, 1f, context);
        double step = watch.Elapsed.TotalSeconds - prompt;
        var reference = GoldenTokens("velocity");
        double distance = Distance(ours, reference);
        output.WriteLine($"{(onTheChip ? "chip" : "processor")}: prompt {prompt:F1} s, step {step:F1} s, relative L2 {distance:F4}, cosine {TensorPrimitives.CosineSimilarity<float>(ours, reference):F6}");
        Assert.True(distance < 0.01, $"relative L2 {distance:F4}");
    }

    /// <summary>The first step of an edit, from the picture and the words on: the converter's way back, the reader, and the transformer with the given picture's rows.</summary>
    [Fact]
    public void OneEditStep_MatchesTheReference()
    {
        const int side = Cells * 16;
        byte[] rgb = ImageIO.LoadRgb(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/H3ImageSdCppGolden/picture.png")!, out int width, out int height);
        Assert.Equal((side, side), (width, height));
        float[] picture = [.. Enumerable.Range(0, 3 * side * side).Select(i => rgb[i % (side * side) * 3 + i / (side * side)] / 255f)];
        using var device = new VulkanBackend();
        float[] tokens;
        using (var vae = SafetensorsLoader.Open(Require("flux2-vae.safetensors")))
            tokens = IdeogramLatent.FromFlux2(Flux2Vae.EncodeTokens(vae, [picture], side, side, device)[0]);
        double given = Distance(tokens, GoldenTokens("edit_given"));

        var states = IdeogramTextConditioning.Encode(Require("Qwen3VL-8B-Instruct-Q8_0.gguf"), "Make the apple green.", withPictures: true);
        using var weights = GgufWeightLoader.Open(Require("ideogram_4.6-Q4_K_M.gguf"));
        using var model = new IdeogramModel(weights, device);
        IdeogramModel.GivenPicture[] pictures = [new(IdeogramLatent.Grouped(tokens, Cells, Cells), Cells / 2, Cells / 2)];
        var ours = model.Forward(GoldenTokens("noise"), Cells, Cells, 1f, model.ProjectText(states), pictures, model.ProjectGiven(pictures));
        double distance = Distance(ours, GoldenTokens("edit_velocity"));
        output.WriteLine($"given picture: relative L2 {given:F4}; step: relative L2 {distance:F4}");
        Assert.True(given < 0.01, $"given picture: relative L2 {given:F4}");
        Assert.True(distance < 0.05, $"step: relative L2 {distance:F4}");
    }

    /// <summary>The noise levels of the reference's twelve steps.</summary>
    [Fact]
    public void NoiseLevels_MatchTheReference()
    {
        float[] reference = [0.999877f, 0.98228f, 0.956065f, 0.918417f, 0.866755f, 0.798491f, 0.711653f, 0.605865f, 0.483578f, 0.351107f, 0.218698f, 0.099007f];
        var ours = IdeogramPipeline.Sigmas(IdeogramPipeline.DefaultSteps, 256, 256);
        for (int i = 0; i < reference.Length; i++) Assert.Equal(reference[i], ours[i], 1e-5f);
        Assert.Equal(0f, ours[^1]);
    }
}
