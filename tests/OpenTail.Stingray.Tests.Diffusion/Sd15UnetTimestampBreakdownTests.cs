using System.Linq;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.StableDiffusion;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Pipeline;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic: where the SD 1.5 UNet's GPU time goes, from Vulkan timestamps, split into self-attention, cross-attention,
// feed-forward, the rest of each spatial transformer (projections and norms) and the ResBlocks. Needs
// STINGRAY_VULKAN_GPU_TIMESTAMPS=1 set before the process starts (the switch is read once). One warm forward at 512 x 512.
public sealed class Sd15UnetTimestampBreakdownTests : HeavyTestBase
{
    private readonly ITestOutputHelper _output;

    public Sd15UnetTimestampBreakdownTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    [Fact]
    public void Sd15_UNet_Vulkan_PerBlockGpuTime()
    {
        Assert.SkipUnless(VulkanBackend.GpuTimestampsEnabled, "run with STINGRAY_VULKAN_GPU_TIMESTAMPS=1 set before the process starts");
        string? modelPath = ModelLocator.FindDeep("v1-5-pruned-emaonly.safetensors");
        Assert.SkipUnless(modelPath is not null, "v1-5-pruned-emaonly.safetensors not found in any _models folder");

        const int latH = 64, latW = 64, inC = 4, contextLen = 77, contextDim = 768;
        var rng = new Random(42);
        var x = new float[inC * latH * latW];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var context = new float[contextLen * contextDim];
        for (int i = 0; i < context.Length; i++) context[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        using var weights = SafetensorsLoader.Open(modelPath!);
        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        using var backend = new VulkanBackend();
        using var unet = new UNet2DConditionModel(unetLoader, prefix: "", backend: backend);
        _ = unet.Forward(x, 500f, context, latH, latW); // warm: residency and pipelines
        _ = unet.Forward(x, 500f, context, latH, latW);

        var segs = backend.LastTimestampSegments.ToList();
        double Sum(Func<string, bool> pick) => segs.Where(s => pick(s.Label)).Sum(s => s.Ns) / 1e6;
        double total = Sum(_ => true);
        double selfAttn = Sum(l => l.EndsWith(".sa", StringComparison.Ordinal));
        double crossAttn = Sum(l => l.EndsWith(".ca", StringComparison.Ordinal));
        double feedFwd = Sum(l => l.EndsWith(".ff", StringComparison.Ordinal));
        double transformerRest = Sum(l => l.EndsWith(".1", StringComparison.Ordinal) || l == "middle_block.1");
        double resBlocks = Sum(l => l.EndsWith(".0", StringComparison.Ordinal) || l == "middle_block.2");
        Log($"[Sd15Breakdown] segments {segs.Count}, total {total:F1} ms");
        Log($"[Sd15Breakdown] self-attention {selfAttn:F1} ms, cross-attention {crossAttn:F1} ms, feed-forward {feedFwd:F1} ms, transformer rest {transformerRest:F1} ms, ResBlocks {resBlocks:F1} ms");
        foreach (var s in segs.OrderByDescending(s => s.Ns).Take(12))
            Log($"[Sd15Breakdown] {s.Label}: {s.Ns / 1e6:F2} ms");
        Assert.True(segs.Count > 60, $"expected per-block and sub-block marks, got {segs.Count}");
    }
    // Diagnostic: the SD 1.5 VAE decode at 512 x 512 on Vulkan, warm, to size the non-UNet part of a generate.
    [Fact]
    public void Sd15_VaeDecode_Vulkan_Time()
    {
        string? modelPath = ModelLocator.FindDeep("v1-5-pruned-emaonly.safetensors");
        Assert.SkipUnless(modelPath is not null, "v1-5-pruned-emaonly.safetensors not found in any _models folder");
        const int latH = 64, latW = 64;
        var rng = new Random(7);
        var latent = new float[4 * latH * latW];
        for (int i = 0; i < latent.Length; i++) latent[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        using var weights = SafetensorsLoader.Open(modelPath!);
        using var backend = new VulkanBackend();
        using var vae = new OpenTail.Stingray.Diffusion.VaeDecoder(new PrefixWeightLoader(weights, "first_stage_model."), backend: backend);
        vae.EnsureGpuResident();
        var cold = System.Diagnostics.Stopwatch.StartNew();
        _ = vae.Decode(latent, latH, latW); // first call: cold weights, pipelines and page-in
        cold.Stop();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        _ = vae.Decode(latent, latH, latW);
        sw.Stop();
        Log($"[Sd15VaeDecode] 512 x 512 Vulkan decode, first call: {cold.Elapsed.TotalMilliseconds:F0} ms, warm: {sw.Elapsed.TotalMilliseconds:F0} ms");
    }
}
