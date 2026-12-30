using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanExpertCacheTests
{
    private const string LongPrompt =
        "Review the following design for a local document search service. The service indexes files, " +
        "stores their metadata, and returns relevant passages for a query. A background worker " +
        "watches for changes and updates the index. Explain how to handle a file that changes " +
        "while it is being indexed, and describe a test that verifies the final search results " +
        "remain consistent after a restart. Include the tradeoffs between rebuilding the index " +
        "and applying incremental updates.";

    [Fact]
    public void CheckpointRoutedExpertLongPrompt()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_EXPERT_LONG") == "1",
            "Opt in to the bounded long-prompt expert cache check.");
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
        int[] prompt = GgufTokenizer.FromGgufModel(model).Encode(LongPrompt).Take(64).ToArray();
        Assert.Equal(64, prompt.Length);
        using var cache = new Qwen4VulkanExperts(gpu);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        pass.AttachVulkanExperts(cache);
        var clock = Stopwatch.StartNew();
        int next = Sampler.Greedy(pass.Prefill(prompt));
        double prefillMs = clock.Elapsed.TotalMilliseconds;
        var before = cache.CacheStats;
        clock.Restart();
        for (int i = 0; i < 8; i++) next = Sampler.Greedy(pass.Forward(next, prompt.Length + i));
        clock.Stop();
        var after = cache.CacheStats;
        Assert.True(after.Hits + after.Misses > before.Hits + before.Misses);
        Console.WriteLine($"Expert cache long prompt={prompt.Length} decode=8 capacity=384 prefillMs={prefillMs:F1} " +
            $"prefillHits={before.Hits} prefillMisses={before.Misses} decodeMs={clock.Elapsed.TotalMilliseconds:F1} " +
            $"decodeHits={after.Hits - before.Hits} decodeMisses={after.Misses - before.Misses} " +
            $"decodeEvictions={after.Evictions - before.Evictions} uploadedMiB={(after.UploadedWeightBytes - before.UploadedWeightBytes) / 1048576.0:F1}");
    }

    [Fact]
    public void CheckpointRoutedExpertResidencyTrace()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_EXPERT_RESIDENCY") == "1",
            "Opt in to the bounded routed-residency comparison.");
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
        int[] prompt = GgufTokenizer.FromGgufModel(model).Encode(LongPrompt).Take(64).ToArray();
        Assert.Equal(64, prompt.Length);
        List<(int Layer, int Expert)> trace = [];
        using var cache = new Qwen4VulkanExperts(gpu, layerAware: false) { TraceExpert = (layer, expert) => trace.Add((layer, expert)) };
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        pass.AttachVulkanExperts(cache);
        int next = Sampler.Greedy(pass.Prefill(prompt));
        var before = cache.CacheStats;
        for (int i = 0; i < 8; i++) next = Sampler.Greedy(pass.Forward(next, prompt.Length + i));
        var after = cache.CacheStats;
        Assert.Equal(after.Hits + after.Misses - before.Hits - before.Misses, (long)trace.Count);
        if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_EXPERT_TRACE_PATH") is { Length: > 0 } tracePath)
            File.WriteAllLines(tracePath, trace.Select(key => $"{key.Layer},{key.Expert}"));
        foreach (int window in new[] { 0, 320, 640, 1280, 2560, -1 })
        {
            int misses = SimulateMisses(trace, Qwen4VulkanExperts.DefaultCapacity, window);
            if (window == 0) Assert.Equal(after.Misses - before.Misses, (long)misses);
            Console.WriteLine($"Expert trace policy={(window == -1 ? "optimal" : window == 0 ? "LRU" : $"frequency-{window}")} " +
                $"accesses={trace.Count} misses={misses}");
        }
    }

    // Window 0 is LRU, -1 is an offline upper bound using future accesses.
    private static int SimulateMisses(List<(int Layer, int Expert)> trace, int capacity, int window)
    {
        Dictionary<(int, int), int> last = [], frequency = [], nextUse = [];
        Queue<(int, int)> history = new();
        int[] next = new int[trace.Count];
        if (window < 0)
        {
            Dictionary<(int, int), int> future = [];
            for (int i = trace.Count - 1; i >= 0; i--)
            {
                next[i] = future.GetValueOrDefault(trace[i], int.MaxValue);
                future[trace[i]] = i;
            }
        }
        int misses = 0;
        for (int i = 0; i < trace.Count; i++)
        {
            var key = trace[i];
            if (window > 0)
            {
                history.Enqueue(key);
                frequency[key] = frequency.GetValueOrDefault(key) + 1;
                if (history.Count > window)
                {
                    var expired = history.Dequeue();
                    if (--frequency[expired] == 0) frequency.Remove(expired);
                }
            }
            if (!last.ContainsKey(key))
            {
                misses++;
                if (last.Count == capacity)
                {
                    var victim = last.Keys.MinBy(k => window < 0
                        ? (-((long)nextUse[k]), (long)last[k])
                        : ((long)frequency.GetValueOrDefault(k), (long)last[k]));
                    last.Remove(victim);
                    nextUse.Remove(victim);
                }
            }
            last[key] = i;
            if (window < 0) nextUse[key] = next[i];
        }
        return misses;
    }

    [Fact]
    public void CheckpointRoutedExpertLayerAwareEviction()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_EXPERT_RESIDENCY") == "1",
            "Opt in to the bounded routed-residency comparison.");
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
        int[] prompt = GgufTokenizer.FromGgufModel(model).Encode(LongPrompt).Take(64).ToArray();
        Assert.Equal(64, prompt.Length);
        float[]? reference = null;
        foreach (bool layerAware in new[] { false, true, true, false })
        {
            using var cache = new Qwen4VulkanExperts(gpu, layerAware: layerAware);
            using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
            pass.AttachVulkanExperts(cache);
            int next = Sampler.Greedy(pass.Prefill(prompt));
            var before = cache.CacheStats;
            var clock = Stopwatch.StartNew();
            ReadOnlySpan<float> logits = default;
            for (int i = 0; i < 8; i++)
            {
                logits = pass.Forward(next, prompt.Length + i);
                next = Sampler.Greedy(logits);
            }
            clock.Stop();
            var after = cache.CacheStats;
            reference ??= logits.ToArray();
            Assert.True(logits.SequenceEqual(reference), "Eviction policy changed logits.");
            Assert.InRange(after.Entries, 1, Qwen4VulkanExperts.DefaultCapacity);
            Console.WriteLine($"Expert eviction layerAware={layerAware} decodeMs={clock.Elapsed.TotalMilliseconds:F1} " +
                $"hits={after.Hits - before.Hits} misses={after.Misses - before.Misses} " +
                $"evictions={after.Evictions - before.Evictions} uploadedMiB={(after.UploadedWeightBytes - before.UploadedWeightBytes) / 1048576.0:F1}");
        }
    }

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
        foreach (int capacity in new[] { 364, 384, 384, 364 })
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
                Assert.Equal(after.Evictions, cache.WeightBufferReuses);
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
