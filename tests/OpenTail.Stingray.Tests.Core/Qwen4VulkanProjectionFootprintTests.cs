using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4VulkanProjectionFootprintTests
{
    private readonly record struct Weight(nint Address, long Cols, long Rows, DType Type, long Bytes);
    private readonly record struct Pass(long Hits, long Misses, long UploadedBytes, long Evictions, long Rejected);

    private static Pass[] Simulate(IReadOnlyList<Weight> access, long capacity)
    {
        var lru = new LinkedList<Weight>();
        var entries = new Dictionary<Weight, LinkedListNode<Weight>>();
        long resident = 0;
        Pass[] passes = new Pass[2];
        for (int pass = 0; pass < passes.Length; pass++)
        {
            long hits = 0, misses = 0, uploaded = 0, evictions = 0, rejected = 0;
            foreach (var weight in access)
            {
                if (weight.Bytes > capacity) { rejected++; continue; }
                if (entries.TryGetValue(weight, out var node))
                {
                    hits++;
                    lru.Remove(node);
                    lru.AddFirst(node);
                    continue;
                }
                misses++;
                while (resident > capacity - weight.Bytes && lru.Last is { } last)
                {
                    resident -= last.Value.Bytes;
                    entries.Remove(last.Value);
                    lru.RemoveLast();
                    evictions++;
                }
                entries.Add(weight, lru.AddFirst(weight));
                resident += weight.Bytes;
                uploaded += weight.Bytes;
            }
            passes[pass] = new(hits, misses, uploaded, evictions, rejected);
        }
        return passes;
    }

    [Fact]
    public void SimulationTracksEvictionAndOversizedWeights()
    {
        var a = new Weight(1, 1, 1, DType.Float32, 4);
        var b = new Weight(2, 1, 1, DType.Float32, 4);
        var big = new Weight(3, 1, 1, DType.Float32, 12);
        var passes = Simulate([a, b, a, big, b], 8);
        Assert.Equal(new Pass(2, 2, 8, 0, 1), passes[0]);
        Assert.Equal(new Pass(4, 0, 0, 0, 1), passes[1]);
        var small = Simulate([a, b, a], 4);
        Assert.Equal(new Pass(0, 3, 12, 2, 0), small[0]);
    }

    [Fact]
    public unsafe void CheckpointProjectionCacheFootprint()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_CACHE_FOOTPRINT") == "1",
            "Opt in to the source-only Vulkan cache footprint audit.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 checkpoint required.");
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        List<Weight> hc = [], ple = [], router = [];
        static Weight Key(Qwen4ExpTensorRef w) => new((nint)w.DataPtr, w.Info.Dimensions[0],
            w.Info.Dimensions[1], w.DType, w.Info.ByteSize);
        static void Mix(List<Weight> list, Qwen4ExpTensorRef? down, Qwen4ExpTensorRef? up, Qwen4ExpTensorRef? inject)
        {
            if (down is not { } d || up is not { } u) return;
            if (inject is { } j && j.DType == d.DType && j.DataPtr == d.DataPtr + d.Info.ByteSize
                && d.Info.ByteSize + j.Info.ByteSize <= 512L * 1024 * 1024)
            {
                var combined = Key(d) with { Rows = d.Info.Dimensions[1] + j.Info.Dimensions[1],
                    Bytes = d.Info.ByteSize + j.Info.ByteSize };
                list.Add(combined);
            }
            else
            {
                list.Add(Key(d));
                if (inject is { } j2) list.Add(Key(j2));
            }
            list.Add(Key(u));
        }
        foreach (var layer in tensors.Layers)
        {
            if (layer.IsPle && layer.PleKey is { } k && layer.PleValue is { } v)
            { ple.Add(Key(k)); ple.Add(Key(v)); }
            Mix(hc, layer.HcAttnDown, layer.HcAttnUp, layer.HcAttnInject);
            Mix(hc, layer.HcFfnDown, layer.HcFfnUp, layer.HcFfnInject);
            if (layer.FfnGateInp is { } r) router.Add(Key(r));
        }
        Mix(hc, tensors.HcHeadDown, tensors.HcHeadUp, null);
        foreach (var (name, access, cap) in new[] { ("hc", hc, 512L), ("ple", ple, 512L), ("router", router, 256L) })
        {
            Assert.NotEmpty(access);
            long unique = access.Distinct().Sum(w => w.Bytes);
            foreach (long mib in new[] { cap, 2 * cap })
            {
                var result = Simulate(access, mib * 1024 * 1024);
                Console.WriteLine($"Qwen4 source-only cache={name} capacityMiB={mib} uniqueMiB={unique / 1048576.0:F1} " +
                    $"cold={result[0]} secondToken={result[1]}");
                Assert.Equal((long)access.Count, result[1].Hits + result[1].Misses + result[1].Rejected);
            }
        }
    }
}
