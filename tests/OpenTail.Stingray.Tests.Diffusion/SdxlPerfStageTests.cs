using System.Diagnostics;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic for the SDXL base performance pass (1.6): the stage split of a full generate at 1024 x 1024 on Vulkan,
// from the pipeline's own stage log (text encode, each denoise step, VAE decode). Two generates on one pipeline: the first
// carries the cold weight reads, the second is the steady state. Four steps keep the run short.
public sealed class SdxlPerfStageTests : HeavyTestBase
{
    [Fact]
    public void SdxlBase_Vulkan_1024_4Steps_StageTimes()
    {
        string? modelPath = ModelLocator.FindDeep("sd_xl_base_1.0.safetensors");
        Assert.SkipUnless(modelPath is not null, "sd_xl_base_1.0.safetensors not found in any _models folder");
        string? tokPath = ModelLocator.FindDeep("clip_tokenizer.json");
        Assert.SkipUnless(tokPath is not null, "clip_tokenizer.json not found in any _models folder");

        using var backend = new VulkanBackend();
        using var pipeline = SdxlPipeline.Load(modelPath!, tokenizerPath: tokPath, backend: backend);
        string outputPath = Path.Combine(Path.GetTempPath(), "sdxl_perf_stage_1024_4step.png");

        for (int run = 1; run <= 2; run++)
        {
            int current = run;
            var sw = Stopwatch.StartNew();
            pipeline.Generate(prompt: "a red apple on a wooden table", negativePrompt: "", width: 1024, height: 1024, steps: 4,
                guidance: 7.5f, seed: 42, outputPath: outputPath,
                log: s => Console.WriteLine($"[SdxlStage run {current}] {s}"));
            sw.Stop();
            Console.WriteLine($"[SdxlStage run {current}] total {sw.Elapsed.TotalSeconds:F1} s");
        }

        Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
    }
}
