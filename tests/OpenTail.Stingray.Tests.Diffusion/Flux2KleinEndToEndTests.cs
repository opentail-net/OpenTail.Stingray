using System.Diagnostics;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Real-weight FLUX.2 Klein 4B generation: the root DiT checkpoint, the Qwen3-4B text encoder, and the VAE from the
// Klein repository folder. Klein is step-distilled, so each step is one transformer pass with no classifier-free guidance.
public sealed class Flux2KleinEndToEndTests : HeavyTestBase
{
    private const string Prompt = "a red apple on a white table";

    private readonly ITestOutputHelper _output;

    public Flux2KleinEndToEndTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    private static (string Dit, string TextEncoder, string Tokenizer, string Vae)? FindKlein()
    {
        string? dit = ModelLocator.FindDeep("flux-2-klein-4b.safetensors");
        if (dit is null) return null;
        string dir = Path.GetDirectoryName(dit)!;
        string te = Path.Combine(dir, "text_encoder");
        string tok = Path.Combine(dir, "tokenizer");
        string vae = Path.Combine(dir, "vae", "diffusion_pytorch_model.safetensors");
        if (!Directory.Exists(te) || !Directory.Exists(tok) || !File.Exists(vae)) return null;
        return (dit, te, tok, vae);
    }

    private void Run(int size, int steps, bool vulkan, string outFile)
    {
        var files = FindKlein();
        Assert.SkipUnless(files is not null, "FLUX.2 Klein checkpoint folder (DiT, text_encoder, tokenizer, vae) not found in any _models folder");

        VulkanBackend? backend = vulkan ? new VulkanBackend() : null;
        try
        {
            var swLoad = Stopwatch.StartNew();
            using var pipeline = Flux2Pipeline.LoadKlein(files!.Value.Dit, files.Value.TextEncoder, files.Value.Tokenizer, files.Value.Vae, backend);
            swLoad.Stop();
            Log($"[KleinE2E {outFile}] load {swLoad.Elapsed.TotalSeconds:F1} s");

            string outputPath = Path.Combine(Path.GetTempPath(), outFile);
            var swGen = Stopwatch.StartNew();
            var rgb = pipeline.Generate(new Flux2GenerationRequest
            {
                Prompt = Prompt,
                Width = size,
                Height = size,
                Steps = steps,
                Guidance = 1f,
                Seed = 42,
                OutputPath = outputPath,
                Progress = (step, total) => Log($"[KleinE2E {outFile}] step {step}/{total}"),
            });
            swGen.Stop();
            Log($"[KleinE2E {outFile}] generate {size}x{size}, {steps} steps, {(vulkan ? "Vulkan" : "CPU")}: {swGen.Elapsed.TotalSeconds:F1} s");

            Assert.True(rgb.Length > 0);
            int nonFinite = 0;
            foreach (float v in rgb) if (!float.IsFinite(v)) nonFinite++;
            Assert.Equal(0, nonFinite);
            Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
        }
        finally
        {
            backend?.Dispose();
        }
    }

    [Fact]
    public void Klein_RealWeights_Smoke_64x64_2Steps_Cpu()
        => Run(size: 64, steps: 2, vulkan: false, outFile: "klein_smoke_64_cpu.png");

    [Fact]
    public void Klein_RealWeights_512_4Steps_Cpu()
        => Run(size: 512, steps: 4, vulkan: false, outFile: "klein_512_4steps_cpu.png");

    [Fact]
    public void Klein_RealWeights_512_4Steps_Vulkan()
        => Run(size: 512, steps: 4, vulkan: true, outFile: "klein_512_4steps_vulkan.png");
}
