using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4ExpertCacheTraceTests
{
    private readonly record struct Route(int Step, int Layer, int[] Experts);
    private readonly record struct Counts(long Hits, long Misses, long Evictions, long UploadedBytes);

    private static Counts Simulate(IReadOnlyList<Route> routes, long[] layerBytes, int capacity, bool layerAware, int warmSteps)
    {
        var policy = new Qwen4ExpertCachePolicy();
        var resident = new HashSet<(int Layer, int Expert)>();
        long hits = 0, misses = 0, evictions = 0, uploaded = 0;
        foreach (var route in routes)
        {
            bool count = route.Step >= warmSteps;
            foreach (int expert in route.Experts)
            {
                var key = (route.Layer, expert);
                if (resident.Contains(key))
                {
                    policy.Touch(key);
                    if (count) hits++;
                    continue;
                }
                if (count) { misses++; uploaded += layerBytes[route.Layer]; }
                if (resident.Count == capacity)
                {
                    var victim = policy.SelectVictim(route.Layer, route.Experts, layerAware);
                    Assert.True(resident.Remove(victim));
                    policy.Remove(victim);
                    if (count) evictions++;
                }
                resident.Add(key);
                policy.Add(key);
            }
        }
        return new(hits, misses, evictions, uploaded);
    }

    // Diagnostic candidate: prefer the current layer, then evict its least
    // frequently used unprotected expert. Age counts every four decode steps.
    private static Counts SimulateAgedFrequency(IReadOnlyList<Route> routes, long[] layerBytes, int capacity, int warmSteps)
    {
        var resident = new HashSet<(int Layer, int Expert)>();
        var history = new Dictionary<(int Layer, int Expert), (int Frequency, long Last)>();
        long hits = 0, misses = 0, evictions = 0, uploaded = 0, tick = 0;
        int previousStep = -1;
        foreach (var route in routes)
        {
            if (route.Step != previousStep && route.Step > 0 && route.Step % 4 == 0)
                foreach (var key in history.Keys.ToArray())
                    history[key] = (history[key].Frequency / 2, history[key].Last);
            previousStep = route.Step;
            bool count = route.Step >= warmSteps;
            foreach (int expert in route.Experts)
            {
                var key = (route.Layer, expert);
                var prior = history.GetValueOrDefault(key);
                history[key] = (prior.Frequency + 1, ++tick);
                if (resident.Contains(key)) { if (count) hits++; continue; }
                if (count) { misses++; uploaded += layerBytes[route.Layer]; }
                if (resident.Count == capacity)
                {
                    // Protect the current route whenever another entry can be evicted.
                    var victim = resident.OrderBy(k => k.Layer == route.Layer && route.Experts.Contains(k.Expert) ? 1 : 0)
                        .ThenBy(k => k.Layer == route.Layer ? 0 : 1)
                        .ThenBy(k => history[k].Frequency).ThenBy(k => history[k].Last).First();
                    resident.Remove(victim);
                    if (count) evictions++;
                }
                resident.Add(key);
            }
        }
        return new(hits, misses, evictions, uploaded);
    }

    // Test-only approximation of next use by layer position. Within a layer, use recency.
    private static Counts SimulateNextLayer(IReadOnlyList<Route> routes, long[] layerBytes, int capacity, int warmSteps)
    {
        var resident = new Dictionary<(int Layer, int Expert), long>();
        long hits = 0, misses = 0, evictions = 0, uploaded = 0, tick = 0;
        foreach (var route in routes)
        {
            bool count = route.Step >= warmSteps;
            foreach (int expert in route.Experts)
            {
                var key = (route.Layer, expert);
                if (resident.ContainsKey(key))
                {
                    resident[key] = ++tick;
                    if (count) hits++;
                    continue;
                }
                if (count) { misses++; uploaded += layerBytes[route.Layer]; }
                if (resident.Count == capacity)
                {
                    var victim = resident.Keys
                        .OrderBy(k => k.Layer == route.Layer && route.Experts.Contains(k.Expert) ? 1 : 0)
                        .ThenByDescending(k => k.Layer == route.Layer ? layerBytes.Length :
                            (k.Layer - route.Layer + layerBytes.Length) % layerBytes.Length)
                        .ThenBy(k => resident[k]).First();
                    resident.Remove(victim);
                    if (count) evictions++;
                }
                resident.Add(key, ++tick);
            }
        }
        return new(hits, misses, evictions, uploaded);
    }

    [Fact]
    public void SimulationCountsWarmAndMeasuredAccesses()
    {
        Route[] routes = [new(0, 0, [0, 1]), new(1, 0, [1, 2]), new(2, 0, [2])];
        var counts = Simulate(routes, [10], 2, layerAware: true, warmSteps: 1);
        Assert.Equal(new Counts(2, 1, 1, 10), counts);
        Assert.Equal(new Counts(2, 1, 1, 10), SimulateAgedFrequency(routes, [10], 2, warmSteps: 1));
        Assert.Equal(new Counts(2, 1, 1, 10), SimulateNextLayer(routes, [10], 2, warmSteps: 1));
    }

    [Fact]
    public void CheckpointDecodeTraceComparesExpertCacheCapacities()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_EXPERT_TRACE_SIMULATION") == "1",
            "Opt in to the bounded CPU routing trace.");
        string? path = Qwen4ExpTestSupport.TrunkPath();
        Assert.SkipUnless(path is not null, Qwen4ExpTestSupport.RequiredMessage);
        using var model = GgufModel.Open(path!);
        int layers = Convert.ToInt32(model.Metadata["qwen4exp.block_count"]);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, layers);
        var tensors = Qwen4ExpTensorSet.Load(model, hp, layers);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        string text = "Review the following design for a local document search service. The service indexes files, " +
            "stores their metadata, and returns relevant passages for a query. A background worker watches for changes. " +
            "Explain how to handle a file that changes while it is being indexed, and describe a test that verifies " +
            "the final search results remain consistent after a restart. ";
        int[] tokens = GgufTokenizer.FromGgufModel(model).Encode(string.Concat(Enumerable.Repeat(text, 3))).Take(76).ToArray();
        Assert.Equal(76, tokens.Length);
        pass.Prefill(tokens[..64]);
        List<Route> routes = [];
        int step = 0;
        pass.ObserveDecodeRoutes = (layer, _, _, experts) => routes.Add(new(step, layer, experts.ToArray()));
        for (; step < 12; step++) pass.Forward(tokens[64 + step], 64 + step);
        Assert.Equal(12 * pass.NumLayers, routes.Count);
        long[] layerBytes = new long[pass.NumLayers];
        for (int layer = 0; layer < pass.NumLayers; layer++)
        {
            var t = tensors.Layers[layer];
            long total = t.FfnDownExps!.Value.Info.ByteSize
                + (t.FfnGateUpExps?.Info.ByteSize ?? (t.FfnGateExps!.Value.Info.ByteSize + t.FfnUpExps!.Value.Info.ByteSize));
            Assert.Equal(0, total % hp.ExpertCount);
            layerBytes[layer] = total / hp.ExpertCount;
        }
        foreach (int capacity in new[] { 384, 500 })
        {
            var counts = SimulateNextLayer(routes, layerBytes, capacity, warmSteps: 4);
            Assert.Equal(routes.Where(r => r.Step >= 4).Sum(r => (long)r.Experts.Length), counts.Hits + counts.Misses);
            Console.WriteLine($"CPU trace capacity={capacity} nextLayer=true hits={counts.Hits} " +
                $"misses={counts.Misses} evictions={counts.Evictions} uploadedMiB={counts.UploadedBytes / 1048576.0:F1}");
        }

        foreach (int capacity in new[] { 384, 500 })
        {
            var counts = SimulateAgedFrequency(routes, layerBytes, capacity, warmSteps: 4);
            Assert.Equal(routes.Where(r => r.Step >= 4).Sum(r => (long)r.Experts.Length), counts.Hits + counts.Misses);
            Console.WriteLine($"CPU trace capacity={capacity} agedFrequency=true hits={counts.Hits} " +
                $"misses={counts.Misses} evictions={counts.Evictions} uploadedMiB={counts.UploadedBytes / 1048576.0:F1}");
        }
        foreach (int capacity in new[] { 320, 384, 420, 500 })
            foreach (bool layerAware in new[] { false, true })
            {
                var counts = Simulate(routes, layerBytes, capacity, layerAware, warmSteps: 4);
                Assert.Equal(routes.Where(r => r.Step >= 4).Sum(r => (long)r.Experts.Length), counts.Hits + counts.Misses);
                Console.WriteLine($"CPU trace capacity={capacity} layerAware={layerAware} hits={counts.Hits} " +
                    $"misses={counts.Misses} evictions={counts.Evictions} uploadedMiB={counts.UploadedBytes / 1048576.0:F1}");
            }
    }
}
