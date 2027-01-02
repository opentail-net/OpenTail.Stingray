using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanPerplexityTests
{
    [Fact]
    public void CheckpointCombinedVulkanTeacherForcedPerplexity()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_PPL") == "1",
            "Opt in to the bounded Vulkan checkpoint perplexity comparison.");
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
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        using var output = new Qwen4VulkanProjection(gpu, tensors.Output);
        using var experts = new Qwen4VulkanExperts(gpu, deviceActivation:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_DEVICE_ACT") == "1");
        using var mixers = new Qwen4VulkanMixers(gpu, 512L * 1024 * 1024, reuseRoutedUploads:
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_CPU_SINGLE") == "1" ||
            Environment.GetEnvironmentVariable("STINGRAY_Q4E_VULKAN_ROUTED_PREFILL_SCRATCH") == "1");
        using var gdn = new Qwen4VulkanGdn(gpu, cacheStates: true);
        using var qsa = new Qwen4VulkanQsa(gpu, scoreIndexer: true, cacheKv: true);
        using var hc = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
        using var ple = new Qwen4VulkanPle(gpu);
        using var router = new Qwen4VulkanRouter(gpu);

        const int prefix = 8, targets = 16;
        (string Name, string Text)[] samples =
        [
            ("code", "A C# method reverses a string by converting it to a character array, reversing the array, and returning a new string."),
            ("json", "Return a JSON object with the keys name and count. The name is sample and the count is three. Include both fields in the result."),
            ("reasoning", "A train travels 60 kilometers in one hour. At the same speed, it travels 120 kilometers in two hours. Multiply the speed by the elapsed time.")
        ];
        double cpuTotal = 0, gpuTotal = 0;
        foreach (var sample in samples)
        {
            int[] tokens = tokenizer.Encode(sample.Text).Take(prefix + targets).ToArray();
            Assert.Equal(prefix + targets, tokens.Length);
            using var cpu = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 64);
            using var hybrid = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 64);
            hybrid.AttachVulkanProjection(output); hybrid.AttachVulkanExperts(experts); hybrid.AttachVulkanMixers(mixers);
            hybrid.AttachVulkanShared(mixers); hybrid.AttachVulkanSharedPrefill(mixers); hybrid.AttachVulkanExpertPrefill(mixers);
            hybrid.AttachVulkanGdn(gdn); hybrid.AttachVulkanQsa(qsa); hybrid.AttachVulkanHc(hc);
            hybrid.AttachVulkanPle(ple); hybrid.AttachVulkanRouter(router);
            double cpuLoss = 0, gpuLoss = 0;
            for (int p = prefix; p < tokens.Length; p++)
            {
                ReadOnlySpan<float> cpuLogits = p == prefix ? cpu.Prefill(tokens[..prefix]) : cpu.Forward(tokens[p - 1], p - 1);
                cpuLoss += NegativeLogLikelihood(cpuLogits, tokens[p]);
                ReadOnlySpan<float> gpuLogits = p == prefix ? hybrid.Prefill(tokens[..prefix]) : hybrid.Forward(tokens[p - 1], p - 1);
                gpuLoss += NegativeLogLikelihood(gpuLogits, tokens[p]);
            }
            Assert.True(double.IsFinite(cpuLoss) && double.IsFinite(gpuLoss));
            cpuTotal += cpuLoss;
            gpuTotal += gpuLoss;
            Console.WriteLine($"Vulkan PPL sample={sample.Name} targets={targets} CPU={Math.Exp(cpuLoss / targets):F6} " +
                $"Vulkan={Math.Exp(gpuLoss / targets):F6} deltaNats={(gpuLoss - cpuLoss) / targets:F6}");
        }
        int count = targets * samples.Length;
        Console.WriteLine($"Vulkan PPL total targets={count} CPU={Math.Exp(cpuTotal / count):F6} " +
            $"Vulkan={Math.Exp(gpuTotal / count):F6} deltaNats={(gpuTotal - cpuTotal) / count:F6}");
    }

    private static double NegativeLogLikelihood(ReadOnlySpan<float> logits, int target)
    {
        float max = float.NegativeInfinity;
        foreach (float value in logits) max = Math.Max(max, value);
        double sum = 0;
        foreach (float value in logits) sum += Math.Exp(value - max);
        return Math.Log(sum) + max - logits[target];
    }
}
