using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanExpertCacheTests
{
    [Fact]
    public unsafe void ExpertProfileSeparatesAllocationAndReload()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 32, hidden = 16, count = 2;
        static ushort[] Weights(int size, float phase) => Enumerable.Range(0, size)
            .Select(i => (ushort)(BitConverter.SingleToUInt32Bits(0.1f * MathF.Sin(i * 0.19f + phase)) >> 16)).ToArray();
        ushort[] gate = Weights(count * hidden * cols, 0), up = Weights(count * hidden * cols, 1),
            down = Weights(count * cols * hidden, 2);
        fixed (ushort* g = gate, u = up, d = down)
        {
            var gi = new GgufTensorInfo("gate", 3, [cols, hidden, count], DType.BFloat16, 0);
            var di = new GgufTensorInfo("down", 3, [hidden, cols, count], DType.BFloat16, 0);
            var layer = new Qwen4ExpLayerTensors { LayerIndex = 0, IsRecurrent = false, IsPle = false,
                FfnGateExps = new("gate", gi, (byte*)g), FfnUpExps = new("up", gi, (byte*)u),
                FfnDownExps = new("down", di, (byte*)d) };
            using var cache = new Qwen4VulkanExperts(gpu, 1);
            float[] input = Enumerable.Range(0, cols).Select(i => MathF.Cos(i * 0.13f)).ToArray();
            float[] output = new float[cols], a = new float[hidden], b = new float[hidden], c = new float[cols];
            void Run(int expert)
            {
                Array.Clear(output);
                cache.Run(layer, input, output, [expert], [1f], hidden, true, a, b, c);
            }
            Run(0);
            Run(1);
            float[] expected = (float[])output.Clone();
            var beforeHit = cache.WeightSetupTimes;
            Run(1);
            Assert.Equal(expected, output);
            Assert.Equal(beforeHit, cache.WeightSetupTimes);
            Assert.Equal(1, cache.WeightBufferReuses);
            if (Environment.GetEnvironmentVariable("STINGRAY_Q4E_PROFILE") == "1")
            {
                Assert.True(beforeHit.AllocationMs > 0);
                Assert.True(beforeHit.ReloadMs > 0);
            }
            using var profile = new StringWriter();
            cache.WriteProfile(profile);
            Assert.Contains("allocationSetupMs=", profile.ToString());
            Assert.Contains("reloadSetupMs=", profile.ToString());
            using var fused = new Qwen4VulkanExperts(gpu, 2, deviceActivation: true);
            foreach (float scale in new[] { 1f, 0.3f })
            {
                for (int i = 0; i < input.Length; i++) input[i] = scale * MathF.Cos(i * 0.13f);
                Array.Clear(output);
                cache.Run(layer, input, output, [0, 1], [0.6f, 0.4f], hidden, true, a, b, c);
                float[] reference = (float[])output.Clone();
                Array.Clear(output);
                fused.Run(layer, input, output, [0, 1], [0.6f, 0.4f], hidden, true, a, b, c);
                for (int i = 0; i < output.Length; i++)
                    Assert.InRange(Math.Abs(output[i] - reference[i]), 0, 0.00002f);
            }
        }
    }

    [Fact]
    public void CheckpointRoutedInputReuseTiming() => CheckRoutedTiming(compareBatch: false);

    [Fact]
    public void CheckpointRoutedPairBatchTiming() => CheckRoutedTiming(compareBatch: true);

    [Fact]
    public void CheckpointRoutedDeviceActivationTiming()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_DEVICE_ACT_TIMING") == "1",
            "Opt in to the bounded routed activation comparison.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var layer = Qwen4ExpTensorSet.Load(model, hp, layers).Layers[19];
        bool separate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
        var gateWeights = (separate ? layer.FfnGateExps : layer.FfnGateUpExps)!.Value;
        int intermediate = checked((int)gateWeights.Info.Dimensions[1]) / (separate ? 1 : 2);
        float[] input = Enumerable.Range(0, hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        float[] gate = new float[intermediate], up = new float[intermediate], down = new float[input.Length];
        float[] output = new float[input.Length];
        int[] indices = Enumerable.Range(0, 8).ToArray();
        float[] weights = Enumerable.Repeat(0.125f, indices.Length).ToArray();
        using var baseline = new Qwen4VulkanExperts(gpu, indices.Length);
        using var candidate = new Qwen4VulkanExperts(gpu, indices.Length, deviceActivation: true);
        void Run(bool fused)
        {
            Array.Clear(output);
            (fused ? candidate : baseline).Run(layer, input, output, indices, weights, intermediate, separate, gate, up, down);
        }
        Run(false);
        float[] expected = (float[])output.Clone();
        void Check()
        {
            double error = 0, energy = 0;
            for (int i = 0; i < output.Length; i++)
            {
                double delta = output[i] - expected[i];
                error += delta * delta;
                energy += (double)expected[i] * expected[i];
            }
            double relative = Math.Sqrt(error / energy);
            Assert.True(double.IsFinite(relative) && relative < 0.005, $"Relative RMS {relative:G6}.");
        }
        Run(true);
        Check();
        const int iterations = 5;
        foreach (bool fused in new[] { false, true, true, false })
        {
            var clock = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++) Run(fused);
            clock.Stop();
            Check();
            Console.WriteLine($"Routed device activation={fused}: {iterations} iterations, {indices.Length} experts, {clock.Elapsed.TotalMilliseconds:F2} ms.");
        }
    }

    [Fact]
    public void CheckpointPairedDownloadTiming() => CheckPairedTiming(comparePinned: false);

    [Fact]
    public void CheckpointPinnedInputTiming() => CheckPairedTiming(comparePinned: true);

    private static void CheckPairedTiming(bool comparePinned)
    {
        string variable = comparePinned ? "STINGRAY_Q4E_TEST_VULKAN_PINNED_INPUT_TIMING" : "STINGRAY_Q4E_TEST_VULKAN_DOWNLOAD_TIMING";
        Assert.SkipUnless(Environment.GetEnvironmentVariable(variable) == "1", "Opt in to the bounded paired projection comparison.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        if (comparePinned) Assert.SkipUnless(gpu.IsIntegratedGpu, "Pinned input comparison requires an iGPU.");
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var layer = Qwen4ExpTensorSet.Load(model, hp, layers).Layers[19];
        bool separate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
        var gateWeights = (separate ? layer.FfnGateExps : layer.FfnGateUpExps)!.Value;
        var upWeights = (separate ? layer.FfnUpExps : layer.FfnGateUpExps)!.Value;
        int rows = checked((int)gateWeights.Info.Dimensions[1]) / (separate ? 1 : 2);
        var gate = Qwen4VulkanExperts.Slice(gateWeights, 0, 0, rows);
        var up = Qwen4VulkanExperts.Slice(upWeights, 0, separate ? 0 : rows, rows);
        using var oldScratch = new Qwen4VulkanProjectionScratch(gpu, batchDownloads: comparePinned, pinInputs: !comparePinned);
        using var newScratch = new Qwen4VulkanProjectionScratch(gpu);
        using var oldGate = new Qwen4VulkanProjection(gpu, gate, oldScratch);
        using var oldUp = new Qwen4VulkanProjection(gpu, up, oldScratch);
        using var newGate = new Qwen4VulkanProjection(gpu, gate, newScratch);
        using var newUp = new Qwen4VulkanProjection(gpu, up, newScratch);
        float[] input = Enumerable.Range(0, hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        float[] first = new float[rows], second = new float[rows];
        Assert.True(oldGate.TryProjectPair(oldUp, input, first, second));
        float[] expectedFirst = (float[])first.Clone(), expectedSecond = (float[])second.Clone();
        Assert.True(newGate.TryProjectPair(newUp, input, first, second));
        Assert.Equal(expectedFirst, first);
        Assert.Equal(expectedSecond, second);
        int iterations = comparePinned ? 100 : 20;
        foreach (bool combined in new[] { true, false, false, true })
        {
            var clock = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++)
                Assert.True(combined
                    ? newGate.TryProjectPair(newUp, input, first, second)
                    : oldGate.TryProjectPair(oldUp, input, first, second));
            clock.Stop();
            Assert.Equal(expectedFirst, first);
            Assert.Equal(expectedSecond, second);
            Console.WriteLine($"{(comparePinned ? "Pinned input" : "Combined downloads")}={combined}: {iterations} pairs, {clock.Elapsed.TotalMilliseconds:F2} ms.");
        }
    }

    private static void CheckRoutedTiming(bool compareBatch)
    {
        string variable = compareBatch ? "STINGRAY_Q4E_TEST_VULKAN_PAIR_TIMING" : "STINGRAY_Q4E_TEST_VULKAN_INPUT_TIMING";
        Assert.SkipUnless(Environment.GetEnvironmentVariable(variable) == "1", "Opt in to the bounded single-layer comparison.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var layer = Qwen4ExpTensorSet.Load(model, hp, layers).Layers[19];
        bool separate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
        var gateWeights = (separate ? layer.FfnGateExps : layer.FfnGateUpExps)!.Value;
        int intermediate = checked((int)gateWeights.Info.Dimensions[1]) / (separate ? 1 : 2);
        float[] input = Enumerable.Range(0, hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        float[] gate = new float[intermediate], up = new float[intermediate], down = new float[input.Length];
        float[] output = new float[input.Length];
        int[] indices = Enumerable.Range(0, 8).ToArray();
        float[] weights = Enumerable.Repeat(0.125f, 8).ToArray();
        using var cache = new Qwen4VulkanExperts(gpu, indices.Length, batchPairs: false);
        using var batched = compareBatch ? new Qwen4VulkanExperts(gpu, indices.Length, batchPairs: true) : null;
        void Run(bool candidate)
        {
            Array.Clear(output);
            (candidate && batched is not null ? batched : cache).Run(layer, input, output, indices, weights,
                intermediate, separate, gate, up, down, reuseRoutedInput: compareBatch || candidate);
        }
        Run(false); // populate weights and warm the projection path
        float[] reference = (float[])output.Clone();
        Run(true);
        Assert.Equal(reference, output);
        const int iterations = 5;
        foreach (bool candidate in new[] { false, true, true, false })
        {
            var clock = Stopwatch.StartNew();
            for (int i = 0; i < iterations; i++) Run(candidate);
            clock.Stop();
            Assert.Equal(reference, output);
            Console.WriteLine($"Routed {(compareBatch ? "pair batching" : "input reuse")}={candidate}: {iterations} iterations, {indices.Length} experts, {clock.Elapsed.TotalMilliseconds:F2} ms.");
        }
    }

    [Fact]
    public void CheckpointRoutedInputReuseMatchesSeparateProjections()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_EXPERT_CACHE") == "1",
            "Opt in to the bounded routed-expert checkpoint check.");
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
        var layer = tensors.Layers[19];
        bool separate = layer.FfnGateExps is not null && layer.FfnUpExps is not null;
        var gateWeights = (separate ? layer.FfnGateExps : layer.FfnGateUpExps)!.Value;
        var upWeights = (separate ? layer.FfnUpExps : layer.FfnGateUpExps)!.Value;
        var downWeights = layer.FfnDownExps!.Value;
        int intermediate = checked((int)gateWeights.Info.Dimensions[1]) / (separate ? 1 : 2);
        float[] input = Enumerable.Range(0, hp.EmbedDim).Select(i => 0.02f * MathF.Sin(i * 0.13f)).ToArray();
        float[] gate = new float[intermediate], up = new float[intermediate], down = new float[input.Length];
        float[] expected = new float[input.Length], actual = new float[input.Length];
        int[] indices = [0, 1];
        float[] weights = [0.6f, 0.4f];
        for (int k = 0; k < indices.Length; k++)
        {
            int expert = indices[k];
            using var g = new Qwen4VulkanProjection(gpu, Qwen4VulkanExperts.Slice(gateWeights, expert, 0, intermediate));
            using var u = new Qwen4VulkanProjection(gpu, Qwen4VulkanExperts.Slice(upWeights, expert, separate ? 0 : intermediate, intermediate));
            using var d = new Qwen4VulkanProjection(gpu, Qwen4VulkanExperts.Slice(downWeights, expert, 0, input.Length));
            g.Project(input, gate);
            u.Project(input, up);
            for (int i = 0; i < intermediate; i++)
            {
                float value = gate[i];
                gate[i] = value / (1 + MathF.Exp(-value)) * up[i];
            }
            d.Project(gate, down);
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(down, weights[k], expected, expected);
        }
        using var cache = new Qwen4VulkanExperts(gpu, 2);
        long ExpertBytes(int expert) =>
            Qwen4VulkanExperts.Slice(gateWeights, expert, 0, intermediate).Info.ByteSize
            + Qwen4VulkanExperts.Slice(upWeights, expert, separate ? 0 : intermediate, intermediate).Info.ByteSize
            + Qwen4VulkanExperts.Slice(downWeights, expert, 0, input.Length).Info.ByteSize;
        Assert.Equal(0, cache.ResidentWeightBytes);
        cache.Run(layer, input, actual, indices, weights, intermediate, separate, gate, up, down);
        Assert.Equal(expected, actual);
        using (var fused = new Qwen4VulkanExperts(gpu, 2, deviceActivation: true))
        {
            float[] result = new float[input.Length];
            fused.Run(layer, input, result, indices, weights, intermediate, separate, gate, up, down);
            double error = 0, energy = 0;
            for (int i = 0; i < result.Length; i++)
            {
                double delta = result[i] - expected[i];
                error += delta * delta;
                energy += (double)expected[i] * expected[i];
            }
            double relative = Math.Sqrt(error / energy);
            Assert.True(double.IsFinite(relative) && relative < 0.005, $"Device activation relative RMS {relative:G6}.");
            Console.WriteLine($"Routed device activation relative RMS: {relative:G6}.");
        }
        Assert.Equal(ExpertBytes(0) + ExpertBytes(1), cache.ResidentWeightBytes);
        cache.Run(layer, input, actual, [2], [1f], intermediate, separate, gate, up, down);
        Assert.Equal(ExpertBytes(2) + ExpertBytes(1), cache.ResidentWeightBytes);
        using var profile = new StringWriter();
        cache.WriteProfile(profile);
        Assert.Contains($"residentWeightBytes={cache.ResidentWeightBytes}", profile.ToString());
        Assert.Contains("entries=2", profile.ToString());
        Assert.Contains("evictions=1", profile.ToString());
        Assert.Contains("bufferReuses=1", profile.ToString());
        Console.WriteLine($"Routed layer 19: {ExpertBytes(0) / 1048576.0:F2} MiB per expert, " +
            $"{cache.ResidentWeightBytes / 1048576.0:F2} MiB resident for two entries (weights only).");
        var sizes = new List<long>();
        foreach (var l in tensors.Layers.Take(hp.NumLayer - hp.NumLayerNextn))
        {
            if (l.FfnDownExps is null) continue;
            bool split = l.FfnGateExps is not null && l.FfnUpExps is not null;
            var g = (split ? l.FfnGateExps : l.FfnGateUpExps)!.Value;
            var u = (split ? l.FfnUpExps : l.FfnGateUpExps)!.Value;
            var d = l.FfnDownExps!.Value;
            int rows = checked((int)g.Info.Dimensions[1]) / (split ? 1 : 2);
            sizes.Add(Qwen4VulkanExperts.Slice(g, 0, 0, rows).Info.ByteSize
                + Qwen4VulkanExperts.Slice(u, 0, split ? 0 : rows, rows).Info.ByteSize
                + Qwen4VulkanExperts.Slice(d, 0, 0, hp.EmbedDim).Info.ByteSize);
        }
        Console.WriteLine($"Across {sizes.Count} layers, expert weight size {sizes.Min() / 1048576.0:F2}–" +
            $"{sizes.Max() / 1048576.0:F2} MiB; 384 entries span {384 * sizes.Min() / 1048576.0:F1}–" +
            $"{384 * sizes.Max() / 1048576.0:F1} MiB of logical weights.");
        // A different input on a new call must replace the previous resident input.
        Array.Clear(actual);
        Array.Clear(expected);
        Array.Clear(input);
        cache.Run(layer, input, actual, indices, weights, intermediate, separate, gate, up, down);
        Assert.All(actual, value => Assert.Equal(0f, value));
    }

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
