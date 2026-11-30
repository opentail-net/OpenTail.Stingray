using System.Linq;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.SDXL;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Pipeline;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic for the SDXL base UNet performance pass (1.6): where the GPU time goes at 1024 x 1024, split into self-attention,
// cross-attention, feed-forward, the rest of each spatial transformer and the ResBlocks. Needs STINGRAY_VULKAN_GPU_TIMESTAMPS=1
// set before the process starts (the switch is read once). One warm forward; the marks come from the SDXL UNet's TsMark calls.
public sealed class SdxlUnetTimestampBreakdownTests : HeavyTestBase
{
    private readonly ITestOutputHelper _output;

    public SdxlUnetTimestampBreakdownTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    [Fact]
    public void Sdxl_UNet_Vulkan_PerBlockGpuTime_1024()
    {
        Assert.SkipUnless(VulkanBackend.GpuTimestampsEnabled, "run with STINGRAY_VULKAN_GPU_TIMESTAMPS=1 set before the process starts");
        string? modelPath = ModelLocator.FindDeep("sd_xl_base_1.0.safetensors");
        Assert.SkipUnless(modelPath is not null, "sd_xl_base_1.0.safetensors not found in any _models folder");

        const int latH = 128, latW = 128, inC = 4, contextLen = 77, contextDim = 2048, addDim = 2816;
        var rng = new Random(42);
        var x = new float[inC * latH * latW];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var context = new float[contextLen * contextDim];
        for (int i = 0; i < context.Length; i++) context[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var addEmbeds = new float[addDim];
        for (int i = 0; i < addDim; i++) addEmbeds[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        using var weights = SafetensorsLoader.Open(modelPath!);
        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        using var backend = new VulkanBackend();
        using var unet = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: backend);
        _ = unet.Forward(x, 500f, context, addEmbeds, latH, latW); // warm: residency and pipelines
        backend.BeginTimestampAccumulation();
        SdxlUNet2DConditionModel.ProfEndBatchMs = 0;
        var wall = System.Diagnostics.Stopwatch.StartNew();
        _ = unet.Forward(x, 500f, context, addEmbeds, latH, latW);
        wall.Stop();
        Log($"[SdxlBreakdown] wall-clock warm forward {wall.Elapsed.TotalMilliseconds:F0} ms (the GPU segments below cover only the GPU timeline)");
        Log($"[SdxlBreakdown] time inside EndBatch (submit + GPU wait per chunk): {SdxlUNet2DConditionModel.ProfEndBatchMs:F0} ms (set STINGRAY_SDXL_PROFILE_BATCH=1 to count it)");

        var segs = backend.TimestampSegmentsSinceBegin.ToList();
        double Sum(Func<string, bool> pick) => segs.Where(s => pick(s.Label)).Sum(s => s.Ns) / 1e6;
        double total = Sum(_ => true);
        double selfAttn = Sum(l => l.EndsWith(".sa", StringComparison.Ordinal));
        double crossAttn = Sum(l => l.EndsWith(".ca", StringComparison.Ordinal));
        double feedFwd = Sum(l => l.EndsWith(".ff", StringComparison.Ordinal));
        double transformerRest = Sum(l => l.EndsWith(".1", StringComparison.Ordinal));
        double resBlocks = Sum(l => l.EndsWith(".0", StringComparison.Ordinal) || l == "middle_block.2");
        Log($"[SdxlBreakdown] segments {segs.Count}, total {total:F1} ms");
        Log($"[SdxlBreakdown] self-attention {selfAttn:F1} ms, cross-attention {crossAttn:F1} ms, feed-forward {feedFwd:F1} ms, transformer rest {transformerRest:F1} ms, ResBlocks {resBlocks:F1} ms");
        foreach (var s in segs.OrderByDescending(s => s.Ns).Take(12))
            Log($"[SdxlBreakdown] {s.Label}: {s.Ns / 1e6:F2} ms");
        Assert.True(segs.Count > 60, $"expected per-block and sub-block marks, got {segs.Count}");
    }
}
