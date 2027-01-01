using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanTimingTests
{
    [Fact]
    public void CheckpointCombinedVulkanProfile()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_PROFILE") == "1",
            "Opt in to the short Vulkan stage profile.");
        Assert.Equal("1", Environment.GetEnvironmentVariable("STINGRAY_Q4E_PROFILE"));
        Assert.True(VulkanBackend.GpuProfileEnabled, "Enable STINGRAY_PROFILE_GPU_SPLIT=1 before starting the test host.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris. The capital of Italy is Rome.")
            .Take(8).ToArray();
        Assert.Equal(8, tokens.Length);
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu, deviceActivation:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_DEVICE_ACT") == "1");
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        pass.AttachVulkanProjection(output); pass.AttachVulkanExperts(experts); pass.AttachVulkanMixers(mixers);
        pass.AttachVulkanShared(mixers); pass.AttachVulkanSharedPrefill(mixers); pass.AttachVulkanExpertPrefill(mixers);
        pass.AttachVulkanGdn(gdn); pass.AttachVulkanQsa(qsa); pass.AttachVulkanHc(hc);
        pass.AttachVulkanPle(ple); pass.AttachVulkanRouter(router);
        VulkanBackend.ResetGpuProfile();
        var clock = Stopwatch.StartNew();
        _ = pass.Prefill(tokens[..4]);
        Console.WriteLine($"Profile prefill wall={clock.Elapsed.TotalMilliseconds:F1}ms");
        VulkanBackend.PrintGpuProfile("prefill");
        VulkanBackend.ResetGpuProfile();
        clock.Restart();
        for (int i = 4; i < tokens.Length; i++) _ = pass.Forward(tokens[i], i);
        Console.WriteLine($"Profile decode wall={clock.Elapsed.TotalMilliseconds:F1}ms");
        VulkanBackend.PrintGpuProfile("decode");
    }

    [Fact]
    public void CheckpointCombinedVulkanInterleavedTiming()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_TIMING") == "1",
            "Opt in to the bounded interleaved Vulkan timing check.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        int[] tokens = GgufTokenizer.FromGgufModel(model)
            .Encode("The capital of France is Paris. The capital of Italy is Rome. Both cities are in Europe.")
            .Take(12).ToArray();
        Assert.Equal(12, tokens.Length);
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu, deviceActivation:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_DEVICE_ACT") == "1");
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024);
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);
        using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
        hybrid.AttachVulkanProjection(output); hybrid.AttachVulkanExperts(experts); hybrid.AttachVulkanMixers(mixers);
        hybrid.AttachVulkanShared(mixers); hybrid.AttachVulkanSharedPrefill(mixers); hybrid.AttachVulkanExpertPrefill(mixers);
        hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); hybrid.AttachVulkanHc(hc);
        hybrid.AttachVulkanPle(ple); hybrid.AttachVulkanRouter(router);

        const int prefix = 4;
        using var process = Process.GetCurrentProcess();
        void Run(Qwen4ExpForwardPass pass, string label, bool cpuPrefill = false)
        {
            pass.CpuPrefillWithVulkan = cpuPrefill;
            pass.ResetCache();
            process.Refresh();
            long workingBefore = process.WorkingSet64;
            long allocatedBefore = GC.GetTotalAllocatedBytes(precise: true);
            var clock = Stopwatch.StartNew();
            ReadOnlySpan<float> logits = pass.Prefill(tokens[..prefix]);
            double prefillMs = clock.Elapsed.TotalMilliseconds;
            clock.Restart();
            for (int p = prefix; p < tokens.Length; p++) logits = pass.Forward(tokens[p], p);
            clock.Stop();
            Assert.False(logits.IsEmpty);
            Assert.True(float.IsFinite(logits[0]));
            long allocated = GC.GetTotalAllocatedBytes(precise: true) - allocatedBefore;
            process.Refresh();
            Console.WriteLine($"Qwen4 timing {label} prefillTokens={prefix} decodeTokens={tokens.Length - prefix} " +
                $"prefillMs={prefillMs:F1} decodeMs={clock.Elapsed.TotalMilliseconds:F1} " +
                $"managedAllocatedMiB={allocated / 1048576.0:F1} workingBeforeMiB={workingBefore / 1048576.0:F1} " +
                $"workingAfterMiB={process.WorkingSet64 / 1048576.0:F1} processPeakMiB={process.PeakWorkingSet64 / 1048576.0:F1}");
        }

        bool measureCpuPrefill = Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_CPU_PREFILL_TIMING") == "1";
        Run(cpu, "cpu-warmup");
        Run(hybrid, "vulkan-warmup");
        if (measureCpuPrefill) Run(hybrid, "cpu-prefill-vulkan-decode-warmup", cpuPrefill: true);
        Run(cpu, "cpu-1");
        Run(hybrid, "vulkan-1");
        if (measureCpuPrefill) Run(hybrid, "cpu-prefill-vulkan-decode-1", cpuPrefill: true);
        if (measureCpuPrefill) Run(hybrid, "cpu-prefill-vulkan-decode-2", cpuPrefill: true);
        Run(hybrid, "vulkan-2");
        Run(cpu, "cpu-2");
    }
}
