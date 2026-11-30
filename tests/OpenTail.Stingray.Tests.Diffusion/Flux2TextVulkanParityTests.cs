using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// The FLUX.2 dev text conditioning through the CPU and the Vulkan Mistral forward passes, on the same real checkpoint and
// prompt. The dev DiT's velocity depends on these embeddings, and a two-step dev run on Vulkan diverges from the CPU run
// only in its text encoder, so the two conditioning tensors should agree closely.
public sealed class Flux2TextVulkanParityTests : HeavyTestBase
{
    private const string Prompt = "a red apple on a wooden table";

    private readonly ITestOutputHelper _output;

    public Flux2TextVulkanParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    [Fact]
    public void Flux2Dev_Mistral_Vulkan_Conditioning_MatchesCpu()
    {
        string? mistralPath = ModelLocator.FindDeep("Mistral-Small-3.2-24B-Instruct-2506-Q4_K_S.gguf");
        Assert.SkipUnless(mistralPath is not null, "Mistral-Small-3.2 Q4_K_S not found in any _models folder");

        using var model = GgufModel.Open(mistralPath!);
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        hp = hp with { NumLayers = Math.Min(hp.NumLayers, Flux2TextConditioning.TapLayers.Max() + 1) };
        var tokenizer = GgufTokenizer.FromGgufModel(model);

        float[] cpuEmbeds;
        int cpuRows;
        using (var cpu = new CpuBackend())
        using (var cpuForward = new ForwardPass(model, cpu, hp))
        {
            (cpuEmbeds, cpuRows) = Flux2TextConditioning.Encode(cpuForward, tokenizer, Prompt);
        }

        float[] gpuEmbeds;
        int gpuRows;
        using (var vb = new VulkanBackend())
        using (var gpuForward = new GpuForwardPass(model, vb, hp, maxContextLength: 512))
        {
            (gpuEmbeds, gpuRows) = Flux2TextConditioning.Encode(gpuForward, tokenizer, Prompt);
        }

        Assert.Equal(cpuRows, gpuRows);
        Assert.Equal(cpuEmbeds.Length, gpuEmbeds.Length);

        int tapDim = cpuEmbeds.Length / cpuRows;
        int realRows = cpuRows; // rows beyond the prompt are zero rows in both
        Log($"[Flux2Text] rows {cpuRows}, tap dimension {tapDim}");

        int blocks = tapDim / 5120;
        for (int tap = 0; tap < blocks; tap++)
        {
            double dot = 0, nc = 0, ng = 0;
            float maxAbs = 0f;
            for (int r = 0; r < realRows; r++)
                for (int d = 0; d < 5120; d++)
                {
                    int idx = r * tapDim + tap * 5120 + d;
                    double c = cpuEmbeds[idx], g = gpuEmbeds[idx];
                    dot += c * g; nc += c * c; ng += g * g;
                    float diff = MathF.Abs((float)(c - g));
                    if (diff > maxAbs) maxAbs = diff;
                }
            Log($"[Flux2Text] tap {tap}: cosine {dot / (Math.Sqrt(nc) * Math.Sqrt(ng)):F6}, max abs diff {maxAbs:G4}, cpu rms {Math.Sqrt(nc / (realRows * 5120.0)):F4}, gpu rms {Math.Sqrt(ng / (realRows * 5120.0)):F4}");
        }

        double dotAll = 0, ncAll = 0, ngAll = 0;
        for (int i = 0; i < cpuRows * tapDim; i++)
        {
            dotAll += (double)cpuEmbeds[i] * gpuEmbeds[i];
            ncAll += (double)cpuEmbeds[i] * cpuEmbeds[i];
            ngAll += (double)gpuEmbeds[i] * gpuEmbeds[i];
        }
        double overall = dotAll / (Math.Sqrt(ncAll) * Math.Sqrt(ngAll));
        Log($"[Flux2Text] overall cosine {overall:F6}");
        Assert.True(overall > 0.999, $"Vulkan Mistral conditioning differs from CPU: overall cosine {overall}");
    }
}
