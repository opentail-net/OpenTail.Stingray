using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.MossImage;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// MOSS-Image with its real files, against stable-diffusion.cpp (checkout 0a45f1e, Vulkan with GGML_VK_DISABLE_F16=1, the same Q4_K_M files):
/// "a red apple on a wooden table" and the empty prompt, 256x256, seed 42, one step from noise. It ran with its BF16 layers and its joined queries, keys and values at full
/// precision (tensor_type_rules): it stores the latter as Q4_K otherwise, though the file has many of the values as Q6_K, and its result is then 1.2 to 1.8% off.
/// </summary>
public sealed class MossImageRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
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
        var halves = MemoryMarshal.Cast<byte, Half>(File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Diffusion/TestData/MossImageSdCppGolden/" + name + ".f16")!));
        var values = new float[halves.Length];
        TensorPrimitives.ConvertToSingle(halves, values);
        return values;
    }

    /// <summary>The reference keeps a picture as planes [channels, height, width]; ours are tokens [height * width, channels].</summary>
    private static float[] GoldenTokens(string name)
    {
        var planes = Golden(name);
        return DiffusionOps.Transpose(planes, planes.Length / (Cells * Cells), Cells * Cells);
    }

    private static double Distance(float[] ours, float[] reference) =>
        Math.Sqrt(ours.Zip(reference, (a, b) => (double)(a - b) * (a - b)).Sum() / reference.Sum(v => (double)v * v));

    /// <summary>The prompt reader. Both programs read a Q4_K_M file with their own rounding, so the states are close and not equal.</summary>
    [Fact]
    public void PromptStates_MatchTheReference()
    {
        var watch = Stopwatch.StartNew();
        var states = MossImageTextConditioning.Encode(Require("Qwen3.5-9B-Q4_K_M.gguf"), Prompt, "");
        output.WriteLine($"{watch.Elapsed.TotalSeconds:F1} s with loading");
        double worst = 1;
        foreach (var (ours, name) in states.Zip(["cond", "uncond"]))
        {
            float[] reference = Golden(name);
            Assert.Equal(reference.Length, ours.Length);
            const int width = 4096;
            for (int i = 0; i < ours.Length / width; i++)
            {
                float cosine = TensorPrimitives.CosineSimilarity<float>(ours.AsSpan(i * width, width), reference.AsSpan(i * width, width));
                output.WriteLine($"{name} token {i}: cosine {cosine:F6}");
                worst = Math.Min(worst, cosine);
            }
            output.WriteLine($"{name}: relative L2 {Distance(ours, reference):F4}");
        }
        Assert.True(worst > 0.99, $"cosine {worst:F6}");
    }

    /// <summary>The first step from the reference's noise and prompt states, for the prompt and for the empty one, which leaves a block out.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OneStep_MatchesTheReference(bool onTheChip)
    {
        using var weights = GgufWeightLoader.Open(Require("MOSS-Image-SFT-Q4_K_M.gguf"));
        using var device = onTheChip ? new VulkanBackend() : null;
        using var model = new MossImageModel(weights, device);
        Assert.Equal(onTheChip, model.RunsOnDevice);
        var noise = GoldenTokens("noise");
        foreach (var (states, velocity, skipped) in new[] { ("cond", "velocity", -1), ("uncond", "velocity_uncond", MossImageModel.GuidanceSkips) })
        {
            var watch = Stopwatch.StartNew();
            var context = model.ProjectText(Golden(states));
            double prompt = watch.Elapsed.TotalSeconds;
            var ours = model.Forward(noise, Cells, Cells, 1f, context, skipped);
            double step = watch.Elapsed.TotalSeconds - prompt;
            float[] reference = GoldenTokens(velocity);
            double distance = Distance(ours, reference);
            output.WriteLine($"{(onTheChip ? "chip" : "processor")}, {states}: prompt {prompt:F1} s, step {step:F1} s, relative L2 {distance:F4}, cosine {TensorPrimitives.CosineSimilarity<float>(ours, reference):F6}");
            Assert.True(distance < 0.01, $"relative L2 {distance:F4}");
        }
    }
}
