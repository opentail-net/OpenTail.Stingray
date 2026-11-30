using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// FLUX.1-dev (guidance-distilled) real-weight runs on Vulkan and CPU. The DiT is city96/FLUX.1-dev-gguf <c>flux1-dev-Q4_K_S.gguf</c>
/// (ungated; Hub commit 3c60ac659f4b1f2ab3ca8bd4488272069b36a148; 6,805,988,640 bytes). The VAE, both text encoders
/// and the tokenizers are the same files the verified schnell run uses. Unlike the schnell test, a missing checkpoint
/// fails here instead of returning early: a silent pass would hide a run that never happened.
/// </summary>
public sealed class FluxDevRealWeightsTests : HeavyTestBase
{
    [Fact]
    public void GenerateApple_4Steps_FluxDev_Vulkan()
    {
        using var vulkan = new VulkanBackend();
        GenerateApple(vulkan, "Vulkan", "flux_dev_apple_verify_20261130.png");
    }

    [Fact]
    public void GenerateApple_4Steps_FluxDev_Cpu()
    {
        GenerateApple(new CpuBackend(), "CPU", "flux_dev_apple_cpu_verify_20261130.png");
    }

    private static void GenerateApple(IComputeBackend backend, string label, string outputFileName)
    {
        string? ditPath = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("flux1-dev-Q4_K_S.gguf");
        string? vaePath = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("ae.safetensors");
        string? clipPath = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("clip_l.safetensors");
        string? clipTok = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("clip_tokenizer.json");
        string? t5Path = OpenTail.Stingray.Engine.Verification.ModelLocator.Find("t5xxl_fp8_e4m3fn.safetensors");
        string? t5Tok = OpenTail.Stingray.Engine.Verification.ModelLocator.Find(Path.Combine("tokenizer_2", "tokenizer.json"));

        Assert.True(ditPath is not null && vaePath is not null && clipPath is not null
            && clipTok is not null && t5Path is not null && t5Tok is not null,
            "FLUX.1-dev run needs flux1-dev-Q4_K_S.gguf plus the schnell VAE, CLIP and T5 files in a model root.");

        var swLoad = Stopwatch.StartNew();
        using var pipeline = ImagePipeline.Load(ditPath!, vaePath!, clipPath!, clipTok!, t5Path!, t5Tok!, backend);
        swLoad.Stop();
        Console.WriteLine($"[FluxDevProfile {label}] Pipeline load took {swLoad.ElapsedMilliseconds} ms (dit: {ditPath})");

        string outputPath = Path.Combine(Path.GetTempPath(), outputFileName);
        if (File.Exists(outputPath)) File.Delete(outputPath);

        var swGen = Stopwatch.StartNew();
        pipeline.Generate(
            prompt: "a red apple on a wooden table",
            width: 512,
            height: 512,
            steps: 4,
            guidance: 3.5f,
            seed: 42,
            outputPath: outputPath);
        swGen.Stop();
        Console.WriteLine($"[FluxDevProfile {label}] pipeline.Generate (4 steps 512x512, guidance 3.5) took {swGen.ElapsedMilliseconds} ms ({swGen.Elapsed.TotalSeconds:F1}s) -> {outputPath}");

        Assert.True(File.Exists(outputPath), $"Expected output file at {outputPath}");
    }
}
