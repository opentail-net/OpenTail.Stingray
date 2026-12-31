using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Core;

public sealed class Qwen4MoeRoutingWorkspaceTests
{
    [Fact]
    public void BucketsPreserveTokenOrderAndReuseBuffersAcrossLayers()
    {
        var workspace = new Qwen4MoeRoutingWorkspace();
        workspace.Prepare(3, 2, 3);
        int[] indices = workspace.TopIndices;
        int[] counts = workspace.Counts;
        int[] pairs = workspace.Pairs;
        new[] { 2, 1, 0, 2, 1, 2 }.CopyTo(indices, 0);
        workspace.Bucketize(2);
        Assert.Equal(new[] { 0, 1, 3, 6 }, counts);
        Assert.Equal(new[] { 2, 1, 4, 0, 3, 5 }, pairs);
        Assert.Equal(new[] { 3, 1, 0, 4, 2, 5 }, workspace.Places);
        Assert.Equal(new[] { 1, 0, 2, 0, 1, 2 }, workspace.Tokens);
        Assert.Equal(new[] { 0, 1, 2 }, workspace.UsedExperts);
        Assert.Equal(3, workspace.MaxCount);

        workspace.Prepare(3, 2, 3);
        Assert.Same(indices, workspace.TopIndices);
        Assert.Same(counts, workspace.Counts);
        Assert.Same(pairs, workspace.Pairs);
        new[] { 1, 0, 1, 0, 1, 0 }.CopyTo(indices, 0);
        workspace.Bucketize(2);
        Assert.Equal(new[] { 0, 3, 6, 6 }, counts);
        Assert.Equal(new[] { 1, 3, 5, 0, 2, 4 }, pairs);
        Assert.Equal(new[] { 0, 1 }, workspace.UsedExperts);
        Assert.Equal(3, workspace.MaxCount);

        workspace.Prepare(1, 1, 2);
        workspace.TopIndices[0] = 1;
        workspace.Bucketize(1);
        Assert.Equal(new[] { 0, 0, 1 }, workspace.Counts);
        Assert.Equal(new[] { 0 }, workspace.Pairs);
        Assert.Equal(new[] { 1 }, workspace.UsedExperts);
    }
    [Fact]
    public void GroupBuffersGrowAndAreReusedForSmallerBatches()
    {
        var workspace = new Qwen4MoeRoutingWorkspace();
        workspace.PrepareGroups(3);
        var outputs = workspace.GroupOutputs;
        var weights = workspace.GroupWeights;
        var inputs = workspace.GroupInputs;
        var lengths = workspace.GroupLengths;
        Assert.Equal(6, outputs.Length);
        workspace.PrepareGroups(2);
        Assert.Same(outputs, workspace.GroupOutputs);
        Assert.Same(weights, workspace.GroupWeights);
        Assert.Same(inputs, workspace.GroupInputs);
        Assert.Same(lengths, workspace.GroupLengths);
        workspace.PrepareGroups(4);
        Assert.Equal(8, workspace.GroupOutputs.Length);
        Assert.NotSame(outputs, workspace.GroupOutputs);
    }

    [Fact]
    public void ProfileRoutingWorkspaceAgainstPreviousAllocations()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_WORKSPACE_PROFILE") == "1",
            "Synthetic routing allocation profile requires explicit opt-in.");
        const int tokens = 64, topK = 8, experts = 512, iterations = 400;
        var random = new Random(419);
        var routes = new int[40][];
        for (int layer = 0; layer < routes.Length; layer++)
        {
            routes[layer] = new int[tokens * topK];
            for (int t = 0; t < tokens; t++)
            {
                int start = random.Next(experts), stride = random.Next(experts / 2) * 2 + 1;
                for (int k = 0; k < topK; k++) routes[layer][t * topK + k] = (start + k * stride) % experts;
            }
        }
        var weights = Enumerable.Repeat(0.125f, tokens * topK).ToArray();
        var workspace = new Qwen4MoeRoutingWorkspace();
        int Run(bool reuse, int iterations)
        {
            int checksum = 0;
            for (int i = 0; i < iterations; i++)
            {
                int[] route = routes[i % routes.Length];
                if (reuse)
                {
                    workspace.Prepare(tokens, topK, experts);
                    route.CopyTo(workspace.TopIndices, 0);
                    weights.CopyTo(workspace.TopWeights, 0);
                    workspace.Bucketize(topK);
                    checksum += workspace.Pairs[17] + workspace.Places[23] + workspace.Tokens[31] + workspace.MaxCount;
                }
                else
                {
                    int[] indices = route.ToArray();
                    float[] topWeights = weights.ToArray();
                    var counts = new int[experts + 1];
                    foreach (int expert in indices) counts[expert + 1]++;
                    for (int x = 0; x < experts; x++) counts[x + 1] += counts[x];
                    var pairs = new int[indices.Length];
                    var fill = (int[])counts.Clone();
                    for (int p = 0; p < indices.Length; p++) pairs[fill[indices[p]]++] = p;
                    var used = new List<int>();
                    int max = 0;
                    for (int x = 0; x < experts; x++)
                    {
                        int count = counts[x + 1] - counts[x];
                        if (count == 0) continue;
                        used.Add(x);
                        max = Math.Max(max, count);
                    }
                    var places = new int[pairs.Length];
                    var tokenOf = new int[pairs.Length];
                    for (int q = 0; q < pairs.Length; q++) { places[pairs[q]] = q; tokenOf[q] = pairs[q] / topK; }
                    checksum += pairs[17] + places[23] + tokenOf[31] + max;
                    GC.KeepAlive(topWeights);
                }
            }
            return checksum;
        }
        Assert.Equal(Run(false, 10), Run(true, 10));
        long oldTicks = 0, newTicks = 0, oldBytes = 0, newBytes = 0;
        foreach (bool reuse in new[] { false, true, true, false })
        {
            long before = GC.GetAllocatedBytesForCurrentThread(), start = Stopwatch.GetTimestamp();
            int checksum = Run(reuse, iterations);
            long elapsed = Stopwatch.GetTimestamp() - start;
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            Assert.Equal(Run(false, iterations), checksum);
            if (reuse) { newTicks += elapsed; newBytes += allocated; }
            else { oldTicks += elapsed; oldBytes += allocated; }
        }
        Console.WriteLine($"Routing buckets, {iterations * 2} iterations per path: previous {Stopwatch.GetElapsedTime(0, oldTicks).TotalMilliseconds:F2} ms / {oldBytes} bytes, reused {Stopwatch.GetElapsedTime(0, newTicks).TotalMilliseconds:F2} ms / {newBytes} bytes.");
        Assert.True(newBytes < oldBytes / 10);
    }

    [Fact]
    public unsafe void CheckpointLayerMajorPrefillMatchesSequentialDecode()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_MOE_WORKSPACE_PARITY") == "1",
            "Checkpoint workspace parity requires explicit opt-in.");
        string? path = ModelLocator.FindDeep("Qwen4-35B-A3B-Q4_K_M.gguf");
        Assert.SkipUnless(path is not null, "Qwen4 GGUF required.");
        using var model = GgufModel.Open(path!);
        var hp = Qwen4ExpHyperparams.FromMetadata(model.Metadata, Convert.ToInt32(model.Metadata["qwen4exp.block_count"]));
        var tensors = Qwen4ExpTensorSet.Load(model, hp, hp.NumLayer);
        using var pass = new Qwen4ExpForwardPass(model, hp, tensors, maxContextLength: 128);
        var gate = tensors.Layers[0].FfnGateInpShexp!.Value;
        var managedGate = pass.GetManagedFloatWeights(gate);
        Assert.Equal(gate.Info.ElementCount, (long)managedGate.Length);
        Assert.Same(managedGate, pass.GetManagedFloatWeights(gate));
        var reference = new float[managedGate.Length];
        int bytes = checked((int)DTypeInfo.ByteSize(gate.Info.ElementCount, gate.DType));
        Dequantize.ToFloat32(new ReadOnlySpan<byte>(gate.DataPtr, bytes), reference, gate.DType, reference.Length);
        Assert.Equal(reference, managedGate);
        float[] source = [1, -2, 3, 4];
        fixed (float* ptr = source)
        {
            var info = gate.Info with { DType = DType.Float32, NDimensions = 1, Dimensions = [source.Length] };
            var tensor = new Qwen4ExpTensorRef("synthetic", info, (byte*)ptr);
            var copy = pass.GetManagedFloatWeights(tensor);
            Assert.Equal(source, copy);
            Assert.Same(copy, pass.GetManagedFloatWeights(tensor));
        }
        var tokenizer = GgufTokenizer.FromGgufModel(model);
        int[] prompt = tokenizer.Encode("Explain how a local document search index stays consistent.").ToArray();
        Assert.True(prompt.Length >= 2);
        Assert.True(pass.CanPrefillLayerMajor(prompt.Length));
        var expected = pass.Prefill(prompt).ToArray();
        pass.ResetCache();
        ReadOnlySpan<float> actual = default;
        for (int i = 0; i < prompt.Length; i++) actual = pass.Forward(prompt[i], i);
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0, xx = 0, yy = 0, error = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double x = expected[i], y = actual[i];
            dot += x * y; xx += x * x; yy += y * y; error += (x - y) * (x - y);
        }
        double cosine = dot / Math.Sqrt(xx * yy), relativeRms = Math.Sqrt(error / xx);
        Console.WriteLine($"Layer-major versus sequential: cosine {cosine:F8}, relative RMS {relativeRms:F8}");
        Assert.True(cosine >= 0.99999 && relativeRms < 0.005);
    }
}
