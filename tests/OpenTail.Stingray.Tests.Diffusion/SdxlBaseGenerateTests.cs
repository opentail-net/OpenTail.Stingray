using System.Diagnostics;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Real-weight generation for SDXL base 1.0 and RealVisXL 5.0 (fp16 single files). Same prompt, size, steps, guidance and
// seed as the SD 1.5 baseline (512x512, 20 steps, CFG 7.5, seed 42, "a red apple on a white table") so the timings and
// the same-prompt sd-cli reference are comparable. Each run times Load and Generate separately and writes its image to
// the temp folder, not to a tracked sample folder.
public sealed class SdxlBaseGenerateTests : HeavyTestBase
{
    private const string BaseFile = "sd_xl_base_1.0.safetensors";
    private const string RealVisFile = "RealVisXL_V5.0_fp16.safetensors";
    private const string Prompt = "a red apple on a white table";

    private readonly ITestOutputHelper _output;

    public SdxlBaseGenerateTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    private void Run(string label, string fileName, string outFile, bool vulkan, int size = 512, int seed = 42, int steps = 20, float guidance = 7.5f)
    {
        string? modelPath = ModelLocator.FindDeep(fileName);
        Assert.SkipUnless(modelPath is not null, $"{fileName} not found in any _models folder");

        VulkanBackend? backend = vulkan ? new VulkanBackend() : null;
        try
        {
            var swLoad = Stopwatch.StartNew();
            string? tokPath = ModelLocator.FindDeep("clip_tokenizer.json");
            Assert.SkipUnless(tokPath is not null, "clip_tokenizer.json not found in any _models folder");
            using var pipeline = SdxlPipeline.Load(modelPath!, tokenizerPath: tokPath, backend: backend);
            swLoad.Stop();
            Log($"[SdxlGen {label}] pipeline.Load took {swLoad.Elapsed.TotalSeconds:F1} s");

            string outputPath = Path.Combine(Path.GetTempPath(), outFile);
            var swGen = Stopwatch.StartNew();
            pipeline.Generate(prompt: Prompt, negativePrompt: "", width: size, height: size, steps: steps,
                guidance: guidance, seed: seed, outputPath: outputPath);
            swGen.Stop();
            Log($"[SdxlGen {label}] pipeline.Generate ({size}x{size}, {steps} steps, CFG {guidance}, seed {seed}) took {swGen.Elapsed.TotalSeconds:F1} s");
            Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
        }
        finally
        {
            backend?.Dispose();
        }
    }

    [Fact]
    public void SdxlBase_Vulkan_512_20Steps()
        => Run("base vulkan", BaseFile, "sdxl_base_vulkan_512_seed42.png", vulkan: true);

    [Fact]
    public void SdxlBase_Vulkan_1024_20Steps()
        => Run("base vulkan 1024", BaseFile, "sdxl_base_vulkan_1024_verify.png", vulkan: true, size: 1024);

    [Fact]
    public void SdxlBase_Vulkan_512_Seed1()
        => Run("base vulkan 512 seed1", BaseFile, "sdxl_base_vulkan_512_seed1.png", vulkan: true, size: 512, seed: 1);

    [Fact]
    public void SdxlBase_Vulkan_512_Seed2()
        => Run("base vulkan 512 seed2", BaseFile, "sdxl_base_vulkan_512_seed2.png", vulkan: true, size: 512, seed: 2);

    [Fact]
    public void SdxlBase_Vulkan_512_Steps2()
        => Run("base vulkan 512 2 steps", BaseFile, "sdxl_base_vulkan_512_steps2.png", vulkan: true, size: 512, steps: 2);

    [Fact]
    public void SdxlBase_Cpu_512_Steps2()
        => Run("base cpu 512 2 steps", BaseFile, "sdxl_base_cpu_512_steps2.png", vulkan: false, size: 512, steps: 2);

    [Fact]
    public void SdxlBase_Vulkan_512_Steps4()
        => Run("base vulkan 512 4 steps", BaseFile, "sdxl_base_vulkan_512_steps4.png", vulkan: true, size: 512, steps: 4);

    [Fact]
    public void SdxlBase_Cpu_512_Steps4()
        => Run("base cpu 512 4 steps", BaseFile, "sdxl_base_cpu_512_steps4.png", vulkan: false, size: 512, steps: 4);

    [Fact]
    public void SdxlBase_Cpu_512_Steps4_GuidancePlus2e4()
        => Run("base cpu 512 4 steps guidance+2e-4", BaseFile, "sdxl_base_cpu_512_steps4_g2e4.png", vulkan: false, size: 512, steps: 4, guidance: 7.5002f);

    [Fact]
    public void SdxlBase_Cpu_512_20Steps()
        => Run("base cpu", BaseFile, "sdxl_base_cpu_verify.png", vulkan: false);

    [Fact]
    public void SdxlBase_Cpu_1024_20Steps()
        => Run("base cpu 1024", BaseFile, "sdxl_base_cpu_1024_verify.png", vulkan: false, size: 1024);

    [Fact]
    public void RealVisXL5_Vulkan_1024_20Steps()
        => Run("realvis vulkan 1024", RealVisFile, "realvisxl5_vulkan_1024_verify.png", vulkan: true, size: 1024);

    [Fact]
    public void RealVisXL5_Cpu_1024_20Steps()
        => Run("realvis cpu 1024", RealVisFile, "realvisxl5_cpu_1024_verify.png", vulkan: false, size: 1024);

    [Fact]
    public void RealVisXL5_Vulkan_512_20Steps()
        => Run("realvis vulkan", RealVisFile, "realvisxl5_vulkan_verify.png", vulkan: true);
}
