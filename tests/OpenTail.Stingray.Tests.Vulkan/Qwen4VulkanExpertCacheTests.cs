using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanExpertCacheTests
{
    [Fact]
    public void CheckpointRoutedExpertCacheReuse()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_EXPERT_CACHE") == "1",
            "Opt in to the bounded routed-expert cache comparison.");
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
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode("The capital of France is Paris.").Take(3).ToArray();
        Assert.Equal(3, tokens.Length);
        float[]? reference = null;
        int run = 0;
        foreach (int capacity in new[] { 384, 500, 500, 384 })
        {
            run++;
            using var cache = new Qwen4VulkanExperts(gpu, capacity);
            using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 32);
            pass.AttachVulkanExperts(cache);
            void Run(int count, string phase)
            {
                pass.ResetCache();
                var before = cache.CacheStats;
                var clock = Stopwatch.StartNew();
                ReadOnlySpan<float> logits = default;
                for (int p = 0; p < count; p++) logits = pass.Forward(tokens[p], p);
                clock.Stop();
                var after = cache.CacheStats;
                Assert.True(after.Hits + after.Misses > before.Hits + before.Misses);
                Assert.InRange(after.Entries, 1, capacity);
                Assert.Equal(after.Misses - after.Evictions, (long)after.Entries);
                if (count == 3)
                {
                    reference ??= logits.ToArray();
                    Assert.True(logits.SequenceEqual(reference), "Cache capacity changed the output logits.");
                }
                Console.WriteLine($"Expert cache run={run} capacity={capacity} phase={phase} tokens={count} ms={clock.Elapsed.TotalMilliseconds:F1} " +
                    $"hits={after.Hits - before.Hits} misses={after.Misses - before.Misses} evictions={after.Evictions - before.Evictions} " +
                    $"uploadedMiB={(after.UploadedWeightBytes - before.UploadedWeightBytes) / 1048576.0:F1} residentEntries={after.Entries}");
            }
            Run(1, "cold");
            Run(1, "repeat");
            Run(3, "sequence");
        }
    }
}
