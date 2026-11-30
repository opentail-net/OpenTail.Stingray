using System.Diagnostics;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Control for the FLUX.2 Klein investigation: the existing dev pipeline (Mistral text encoder, dev DiT) at the same size,
// steps, prompt and backend as the Klein run. If dev produces a coherent image on this code and Klein does not, the fault is
// specific to Klein; if dev also fails, it is in the shared path.
public sealed class Flux2DevControlTests : HeavyTestBase
{
    private const string Prompt = "a red apple on a white table";

    private readonly ITestOutputHelper _output;

    public Flux2DevControlTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void Flux2Dev_RealWeights_512_4Steps_Vulkan()
    {
        string? dit = ModelLocator.FindDeep("flux2-dev-Q4_K_S.gguf");
        string? mistral = ModelLocator.FindDeep("Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S.gguf");
        string? vae = ModelLocator.FindDeep("flux2-vae.safetensors");
        Assert.SkipUnless(dit is not null && mistral is not null && vae is not null,
            "FLUX.2 dev DiT, Mistral text encoder or VAE not found in any _models folder");

        using var backend = new VulkanBackend();
        var swLoad = Stopwatch.StartNew();
        using var pipeline = Flux2Pipeline.Load(dit!, mistral!, vae!, ditBackend: backend);
        swLoad.Stop();
        _output.WriteLine($"[Flux2DevControl] load {swLoad.Elapsed.TotalSeconds:F1} s");

        string outputPath = Path.Combine(Path.GetTempPath(), "flux2_dev_512_4steps_vulkan.png");
        var swGen = Stopwatch.StartNew();
        var rgb = pipeline.Generate(new Flux2GenerationRequest
        {
            Prompt = Prompt,
            Width = 512,
            Height = 512,
            Steps = 4,
            Guidance = 3.5f,
            Seed = 42,
            OutputPath = outputPath,
        });
        swGen.Stop();
        _output.WriteLine($"[Flux2DevControl] generate 512x512, 4 steps, Vulkan: {swGen.Elapsed.TotalSeconds:F1} s");
        Console.WriteLine($"[Flux2DevControl] generate 512x512, 4 steps, Vulkan: {swGen.Elapsed.TotalSeconds:F1} s");

        Assert.True(rgb.Length > 0);
        Assert.True(File.Exists(outputPath), $"expected output at {outputPath}");
    }
}
