using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using System.Diagnostics;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanProjectionScratchTests
{
    [Fact]
    public void BufferReplacementFailureClearsOwnershipAndAllowsRetry()
    {
        object original = new();
        object? buffer = original;
        int freed = 0;
        void Free(object item) { Assert.Same(original, item); freed++; }
        Assert.Throws<InvalidOperationException>(() =>
            Qwen4VulkanMixers.ReplaceBuffer(ref buffer, Free, () => throw new InvalidOperationException()));
        Assert.Null(buffer);
        Assert.Equal(1, freed);
        object replacement = new();
        Qwen4VulkanMixers.ReplaceBuffer(ref buffer, Free, () => replacement);
        Assert.Same(replacement, buffer);
        Assert.Equal(1, freed);
    }

    [Fact]
    public void ProjectionScratchCountsUniqueBuffersAndReleasesThem()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var scratch = new Qwen4VulkanProjectionScratch(gpu);
        Assert.Equal(0, scratch.LogicalBytes);
        scratch.Get(gpu, 32, 16);
        scratch.Get(gpu, 32, 16);
        scratch.Get(gpu, 16, 8);
        scratch.GetPairOutput(16);
        scratch.GetPairOutput(16);
        Assert.Equal((32L + 16 + 16 + 8 + 16) * sizeof(float), scratch.LogicalBytes);
        scratch.Dispose();
        Assert.Equal(0, scratch.LogicalBytes);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(19)]
    public unsafe void Bf16SharedAndRoutedPrefillMatchReference(int tokens)
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 32, hidden = 16, experts = 2;
        static ushort[] Weights(int length, float phase) => Enumerable.Range(0, length)
            .Select(i => (ushort)(BitConverter.SingleToUInt32Bits(0.1f * MathF.Sin(i * 0.19f + phase)) >> 16)).ToArray();
        ushort[] gate = Weights(experts * hidden * cols, 0.1f), up = Weights(experts * hidden * cols, 1.1f);
        ushort[] down = Weights(experts * cols * hidden, 2.1f);
        float[] input = Enumerable.Range(0, tokens * cols).Select(i => MathF.Cos(i * 0.11f)).ToArray();
        float[] routeWeights = Enumerable.Range(0, tokens * 2).Select(i => i % 2 == 0 ? 0.7f : 0.3f).ToArray();
        int[] routeExperts = Enumerable.Range(0, tokens * 2).Select(i => (i / 2 + i % 2) % 2).ToArray();
        int[] pairOrder = Enumerable.Range(0, tokens * 2).OrderBy(i => routeExperts[i]).ToArray();
        static float[] Project(ushort[] w, int expert, int rows, int columns, ReadOnlySpan<float> x)
        {
            float[] y = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                for (int c = 0; c < columns; c++)
                    sum += (double)BitConverter.UInt32BitsToSingle((uint)w[(expert * rows + r) * columns + c] << 16) * x[c];
                y[r] = (float)sum;
            }
            return y;
        }
        float[] Expert(int e, ReadOnlySpan<float> x)
        {
            float[] g = Project(gate, e, hidden, cols, x), u = Project(up, e, hidden, cols, x);
            for (int i = 0; i < hidden; i++) g[i] = g[i] / (1 + MathF.Exp(-g[i])) * u[i];
            return Project(down, e, cols, hidden, g);
        }
        static void Match(float[] expected, float[] actual)
        {
            for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 0.00002f);
        }
        fixed (ushort* g = gate, u = up, d = down)
        {
            var gi = new GgufTensorInfo("gate", 3, [cols, hidden, experts], DType.BFloat16, 0);
            var di = new GgufTensorInfo("down", 3, [hidden, cols, experts], DType.BFloat16, 0);
            var gr = new Qwen4ExpTensorRef("gate", gi, (byte*)g);
            var ur = new Qwen4ExpTensorRef("up", gi, (byte*)u);
            var dr = new Qwen4ExpTensorRef("down", di, (byte*)d);
            using var mixers = new Qwen4VulkanMixers(gpu, 1024 * 1024);
            float[] shared = new float[tokens * cols], routed = new float[tokens * cols];
            Assert.True(mixers.TrySharedBatch(Qwen4VulkanExperts.Slice(gr, 0, 0, hidden),
                Qwen4VulkanExperts.Slice(ur, 0, 0, hidden), Qwen4VulkanExperts.Slice(dr, 0, 0, cols),
                input, shared, tokens, cols, hidden, cols));
            Assert.True(mixers.TryRoutedBatch(gr, ur, dr, 0, [0, 1], [0, tokens, tokens * 2], pairOrder,
                routeWeights, input, routed, tokens, 2, cols, hidden));
            // The shared/routed batch workspace is retained once, together with four routing buffers.
            long batchElements = 16L * (cols + 2 * hidden + cols);
            long routeElements = (long)tokens * 2 * cols + 16 + tokens * 2 + tokens * cols;
            Assert.Equal((batchElements + routeElements) * sizeof(float), mixers.WorkspaceBytes);
            using var transient = new Qwen4VulkanMixers(gpu, 1024 * 1024, reuseRoutedUploads: true);
            float[] reused = new float[tokens * cols];
            Assert.True(transient.TryRoutedBatch(gr, ur, dr, 0, [0, 1], [0, tokens, tokens * 2], pairOrder,
                routeWeights, input, reused, tokens, 2, cols, hidden));
            Match(routed, reused);
            Assert.True(transient.TryRoutedBatch(gr, ur, dr, 0, [0, 1], [0, tokens, tokens * 2], pairOrder,
                routeWeights, input, reused, tokens, 2, cols, hidden));
            Assert.Equal(1, transient.RoutedUploadStats.Allocations);
            Assert.Equal(3, transient.RoutedUploadStats.Reloads);
            // A subsequent chunk using the same expert should retain its uploaded weights.
            int[] singleOrder = Enumerable.Range(0, tokens).ToArray();
            float[] singleWeights = Enumerable.Repeat(1f, tokens).ToArray();
            float[] single = new float[tokens * cols], repeated = new float[tokens * cols];
            Assert.True(mixers.TryRoutedBatch(gr, ur, dr, 0, [0], [0, tokens, tokens], singleOrder,
                singleWeights, input, single, tokens, 1, cols, hidden));
            for (int i = 0; i < 2; i++)
                Assert.True(transient.TryRoutedBatch(gr, ur, dr, 0, [0], [0, tokens, tokens], singleOrder,
                    singleWeights, input, repeated, tokens, 1, cols, hidden));
            Match(single, repeated);
            Assert.Equal(1, transient.RoutedUploadStats.Allocations);
            Assert.Equal(4, transient.RoutedUploadStats.Reloads);
            Assert.Equal(1, transient.RoutedUploadStats.Hits);
            Assert.Equal(3L * cols * hidden * sizeof(ushort), transient.RoutedUploadStats.ResidentBytes);
            Assert.Equal(0, transient.CacheStats.ResidentBytes);
            Assert.True(transient.TrySharedBatch(Qwen4VulkanExperts.Slice(gr, 0, 0, hidden),
                Qwen4VulkanExperts.Slice(ur, 0, 0, hidden), Qwen4VulkanExperts.Slice(dr, 0, 0, cols),
                input, reused, tokens, cols, hidden, cols, routedPrefill: true));
            Match(shared, reused);
            using var warm = new Qwen4VulkanMixers(gpu, 1024 * 1024, reuseRoutedUploads: true);
            Assert.True(warm.TrySharedBatch(Qwen4VulkanExperts.Slice(gr, 0, 0, hidden),
                Qwen4VulkanExperts.Slice(ur, 0, 0, hidden), Qwen4VulkanExperts.Slice(dr, 0, 0, cols),
                input, shared, tokens, cols, hidden, cols));
            var before = warm.CacheStats;
            Assert.True(warm.TryRoutedBatch(gr, ur, dr, 0, [0], [0, tokens, tokens], singleOrder,
                singleWeights, input, repeated, tokens, 1, cols, hidden));
            Match(single, repeated);
            Assert.Equal(1, warm.RoutedUploadStats.CacheHits);
            Assert.Equal(0, warm.RoutedUploadStats.Allocations);
            Assert.Equal(0, warm.RoutedUploadStats.UploadedBytes);
            Assert.Equal(before.Evictions, warm.CacheStats.Evictions);
            Assert.Equal(before.UploadedBytes, warm.CacheStats.UploadedBytes);
            var groupsBefore = warm.RoutedGroupStats;
            Assert.True(warm.TryRoutedBatch(gr, ur, dr, 0, [0, 1], [0, 1, 2], [0, 1],
                singleWeights, input, repeated, 2, 1, cols, hidden));
            var groupsAfter = warm.RoutedGroupStats;
            Assert.Equal(2, groupsAfter.Single - groupsBefore.Single);
            Assert.Equal(6L * cols * hidden * sizeof(ushort), groupsAfter.SingleWeightBytes - groupsBefore.SingleWeightBytes);
            for (int t = 0; t < tokens; t++)
            {
                var x = input.AsSpan(t * cols, cols);
                Match(Expert(0, x), shared.AsSpan(t * cols, cols).ToArray());
                float[] expected = new float[cols];
                for (int k = 0; k < 2; k++)
                {
                    var result = Expert(routeExperts[t * 2 + k], x);
                    for (int c = 0; c < cols; c++) expected[c] += routeWeights[t * 2 + k] * result[c];
                }
                Match(expected, routed.AsSpan(t * cols, cols).ToArray());
            }
            Assert.Equal(1, mixers.SharedBatchCalls);
            Assert.Equal(2, mixers.RoutedBatchCalls);
            Assert.Equal((long)tokens * 12, mixers.BatchProjectedTokenRows);
        }
    }

    [Fact]
    public unsafe void Q8RoutedPartialTilesMatchReference()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 256, hidden = 256, tokens = 19, experts = 2;
        static byte[] Weights(int elements, float phase)
        {
            byte[] data = new byte[elements / 32 * 34];
            for (int block = 0; block < elements / 32; block++)
            {
                int at = block * 34;
                BitConverter.TryWriteBytes(data.AsSpan(at, 2), BitConverter.HalfToUInt16Bits((Half)0.0005f));
                for (int i = 0; i < 32; i++)
                    data[at + 2 + i] = unchecked((byte)(sbyte)(80 * MathF.Sin((block * 32 + i) * 0.017f + phase)));
            }
            return data;
        }
        static float[] Project(byte[] w, int expert, int rows, int columns, ReadOnlySpan<float> input)
        {
            float[] result = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                int start = (expert * rows + r) * (columns / 32 * 34);
                for (int c = 0; c < columns; c++)
                {
                    int block = start + c / 32 * 34;
                    float scale = (float)BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(w, block));
                    sum += scale * (sbyte)w[block + 2 + c % 32] * (double)input[c];
                }
                result[r] = (float)sum;
            }
            return result;
        }
        byte[] gate = Weights(experts * hidden * cols, 0.2f), up = Weights(experts * hidden * cols, 1.2f),
            down = Weights(experts * cols * hidden, 2.2f);
        float[] input = Enumerable.Range(0, tokens * cols).Select(i => MathF.Cos(i * 0.13f)).ToArray();
        float[] output = new float[tokens * cols], weights = Enumerable.Repeat(1f, tokens).ToArray();
        int[] order = Enumerable.Range(0, tokens).OrderBy(t => t % experts).ToArray();
        fixed (byte* g = gate, u = up, d = down)
        {
            var gi = new GgufTensorInfo("gate", 3, [cols, hidden, experts], DType.Q8_0, 0);
            var di = new GgufTensorInfo("down", 3, [hidden, cols, experts], DType.Q8_0, 0);
            using var mixers = new Qwen4VulkanMixers(gpu, 4 * 1024 * 1024);
            Assert.True(mixers.TryRoutedBatch(new("gate", gi, g), new("up", gi, u), new("down", di, d),
                0, [0, 1], [0, 10, tokens], order, weights, input, output, tokens, 1, cols, hidden));
            Assert.Equal((long)tokens * 3, mixers.BatchProjectedTokenRows);
            using var transient = new Qwen4VulkanMixers(gpu, 4 * 1024 * 1024, reuseRoutedUploads: true);
            float[] reused = new float[output.Length];
            Assert.True(transient.TryRoutedBatch(new("gate", gi, g), new("up", gi, u), new("down", di, d),
                0, [0, 1], [0, 10, tokens], order, weights, input, reused, tokens, 1, cols, hidden));
            Assert.Equal(1, transient.RoutedUploadStats.Allocations);
            Assert.Equal(1, transient.RoutedUploadStats.Reloads);
            Assert.Equal(3L * cols * hidden / 32 * 34, transient.RoutedUploadStats.ResidentBytes);
            Assert.Equal(2, transient.RoutedGroupStats.FiveToSixteen);
            Assert.Equal(0, transient.RoutedGroupStats.Single);
            for (int i = 0; i < output.Length; i++) Assert.InRange(Math.Abs(output[i] - reused[i]), 0, 0.00002f);
            for (int t = 0; t < tokens; t++)
            {
                var x = input.AsSpan(t * cols, cols);
                float[] gv = Project(gate, t % experts, hidden, cols, x), uv = Project(up, t % experts, hidden, cols, x);
                for (int i = 0; i < hidden; i++) gv[i] = gv[i] / (1 + MathF.Exp(-gv[i])) * uv[i];
                float[] expected = Project(down, t % experts, cols, hidden, gv);
                for (int i = 0; i < cols; i++) Assert.InRange(Math.Abs(output[t * cols + i] - expected[i]), 0, 0.0002f);
            }
        }
    }

    [Theory]
    [InlineData(35, 19)]
    [InlineData(256, 64)]
    public unsafe void Bf16ProjectionMatchesFullPrecisionReference(int cols, int rows)
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        ushort[] weights = new ushort[cols * rows], other = new ushort[cols * rows];
        float[] input = new float[cols * 3];
        for (int i = 0; i < weights.Length; i++)
        {
            weights[i] = (ushort)(BitConverter.SingleToUInt32Bits(0.03f * MathF.Sin(i * 0.13f)) >> 16);
            other[i] = (ushort)(BitConverter.SingleToUInt32Bits(0.02f * MathF.Cos(i * 0.17f)) >> 16);
        }
        for (int i = 0; i < input.Length; i++) input[i] = MathF.Sin(i * 0.07f);
        float[] Reference(ushort[] w, ReadOnlySpan<float> x)
        {
            float[] result = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                for (int c = 0; c < cols; c++)
                    sum += BitConverter.UInt32BitsToSingle((uint)w[r * cols + c] << 16) * (double)x[c];
                result[r] = (float)sum;
            }
            return result;
        }
        static void Match(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 0.0002f);
        }
        fixed (ushort* a = weights, b = other)
        {
            var info = new GgufTensorInfo("weight", 2, [cols, rows], DType.BFloat16, 0);
            var firstWeight = new Qwen4ExpTensorRef("first", info, (byte*)a);
            var secondWeight = new Qwen4ExpTensorRef("second", info, (byte*)b);
            using var scratch = new Qwen4VulkanProjectionScratch(gpu);
            using var first = new Qwen4VulkanProjection(gpu, firstWeight, scratch);
            using var second = new Qwen4VulkanProjection(gpu, secondWeight, scratch);
            float[] actual = new float[rows], secondActual = new float[rows];
            first.Project(input.AsSpan(0, cols), actual);
            Match(Reference(weights, input.AsSpan(0, cols)), actual);
            Assert.True(first.TryProjectPair(second, input.AsSpan(0, cols), actual, secondActual));
            Match(Reference(weights, input.AsSpan(0, cols)), actual);
            Match(Reference(other, input.AsSpan(0, cols)), secondActual);
            float[] batch = new float[3 * rows];
            Assert.True(first.TryProjectBatch(input, batch, 3));
            for (int t = 0; t < 3; t++)
                Match(Reference(weights, input.AsSpan(t * cols, cols)), batch.AsSpan(t * rows, rows).ToArray());
            using var mixers = new Qwen4VulkanMixers(gpu, 1024 * 1024);
            Array.Clear(batch);
            Assert.True(mixers.TryProjectBatch(firstWeight, input, batch, 3, cols, rows));
            for (int t = 0; t < 3; t++)
                Match(Reference(weights, input.AsSpan(t * cols, cols)), batch.AsSpan(t * rows, rows).ToArray());
            // A one-weight cache forces eviction while the shape workspace survives.
            using var shared = new Qwen4VulkanMixers(gpu, info.ByteSize, shareProjectionScratch: true);
            Assert.True(shared.TryProject(firstWeight, input.AsSpan(0, cols), actual));
            Match(Reference(weights, input.AsSpan(0, cols)), actual);
            Assert.True(shared.TryProject(secondWeight, input.AsSpan(0, cols), actual));
            Match(Reference(other, input.AsSpan(0, cols)), actual);
            Assert.True(shared.TryProject(firstWeight, input.AsSpan(0, cols), actual));
            Match(Reference(weights, input.AsSpan(0, cols)), actual);
            Assert.Equal(1, shared.ProjectionWorkspaceCount);
            first.Reload(secondWeight);
            first.Project(input.AsSpan(0, cols), actual);
            Match(Reference(other, input.AsSpan(0, cols)), actual);
        }
        Assert.True(Qwen4VulkanExperts.Supports(DType.BFloat16));
    }

    [Fact]
    public void PairedStagingReadsBothOddLengthRegions()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        var first = gpu.Upload([1f, 2f, 3f], TensorShape.D1(3));
        var second = gpu.Upload([4f, 5f, 6f], TensorShape.D1(3));
        try
        {
            gpu.BeginRecord();
            try { gpu.RecordDownloadPairToStaging(first, second, 3); }
            finally { gpu.EndRecordAndSubmit(); }
            float[] a = [-1, 0, 0, 0, -1], b = [-2, 0, 0, 0, -2];
            gpu.ReadPairFromStaging(a.AsSpan(1, 3), b.AsSpan(1, 3));
            Assert.Equal(new float[] { -1, 1, 2, 3, -1 }, a);
            Assert.Equal(new float[] { -2, 4, 5, 6, -2 }, b);
            Assert.Throws<ArgumentException>(() => gpu.ReadPairFromStaging(a, b.AsSpan(0, 3)));
        }
        finally { gpu.Free(second); gpu.Free(first); }
    }

    [Fact]
    public unsafe void SharedScratchRetainsRoutedInputAcrossDifferentDownWorkspace()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var scratch = new Qwen4VulkanProjectionScratch(gpu);
        const int cols = 256, rows = 128;
        float[] weights = Enumerable.Range(0, cols * rows).Select(i => MathF.Sin(i * 0.03f) * 0.1f).ToArray();
        float[] other = weights.Select(v => -v).ToArray();
        float[] input = Enumerable.Range(0, cols).Select(i => MathF.Cos(i * 0.07f)).ToArray();
        var forward = new GgufTensorInfo("forward", 2, [cols, rows], DType.Float32, 0);
        var reverse = new GgufTensorInfo("reverse", 2, [rows, cols], DType.Float32, 0);
        fixed (float* p = weights, q = other)
        {
            using var first = new Qwen4VulkanProjection(gpu, new("a", forward, (byte*)p), scratch);
            using var second = new Qwen4VulkanProjection(gpu, new("b", forward, (byte*)q), scratch);
            using var down = new Qwen4VulkanProjection(gpu, new("d", reverse, (byte*)p), scratch);
            Assert.True(first.SharesInputWorkspace(second));
            Assert.False(first.SharesInputWorkspace(down));
            float[] expected = new float[rows], expectedOther = new float[rows];
            float[] actual = new float[rows], scratchOut = new float[rows];
            second.Project(input, expected);
            first.Project(input, expectedOther);
            Assert.True(first.TryProjectPair(second, input, actual, scratchOut));
            Assert.Equal(expectedOther, actual);
            Assert.Equal(expected, scratchOut);
            down.Project(actual, new float[cols]);
            Assert.True(second.TryProjectPair(first, input, actual, scratchOut, inputAlreadyUploaded: true));
            Assert.Equal(expected, actual);
            Assert.Equal(expectedOther, scratchOut);
            float[] changed = input.Select(v => -v).ToArray();
            second.Project(changed, expected);
            first.Project(input, scratchOut); // leave a different input resident before re-uploading
            Assert.True(second.TryProjectPair(first, changed, actual, scratchOut));
            Assert.Equal(expected, actual);
        }
    }

    [Fact]
    public void CheckpointWeightReloadTiming()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_WEIGHT_UPLOAD_TIMING") == "1",
            "Opt in to the bounded weight upload comparison.");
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
        var down = tensors.Layers[19].FfnDownExps!.Value;
        Assert.True(Qwen4VulkanExperts.Supports(down.DType));
        const int count = 16;
        var weights = Enumerable.Range(0, count).Select(expert =>
            Qwen4VulkanExperts.Slice(down, expert, 0, checked((int)down.Info.Dimensions[1]))).ToArray();
        int cols = checked((int)weights[0].Info.Dimensions[0]), rows = checked((int)weights[0].Info.Dimensions[1]);
        float[] input = Enumerable.Range(0, cols).Select(i => 0.02f * MathF.Sin(i * 0.1f)).ToArray();
        float[] output = new float[rows];
        float[]? reference = null;
        // Warm both paths, then alternate order to limit first-use bias.
        using (var warm = new Qwen4VulkanProjection(gpu, weights[0]))
        {
            warm.Reload(weights[1]);
            warm.Project(input, output);
        }
        foreach (bool reuse in new[] { false, true, true, false })
        {
            using var scratch = new Qwen4VulkanProjectionScratch(gpu);
            var projection = new Qwen4VulkanProjection(gpu, weights[0], scratch);
            try
            {
                var clock = Stopwatch.StartNew();
                for (int i = 1; i < count; i++)
                {
                    if (reuse) projection.Reload(weights[i]);
                    else
                    {
                        projection.Dispose();
                        projection = new Qwen4VulkanProjection(gpu, weights[i], scratch);
                    }
                }
                clock.Stop();
                projection.Project(input, output);
                reference ??= (float[])output.Clone();
                Assert.Equal(reference, output);
                Console.WriteLine($"Weight upload reuse={reuse}: {count - 1} replacements, {clock.Elapsed.TotalMilliseconds:F2} ms, dtype {down.DType}, bytes per weight {weights[0].Info.ByteSize}");
            }
            finally { projection.Dispose(); }
        }
    }

    [Fact]
    public unsafe void SharedScratchSurvivesProjectionEviction()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var scratch = new Qwen4VulkanProjectionScratch(gpu);
        const int cols = 256, rows = 128;
        float[] weights = Enumerable.Range(0, cols * rows).Select(i => MathF.Sin(i * 0.03f) * 0.1f).ToArray();
        float[] other = weights.Select(v => -v).ToArray();
        float[] input = Enumerable.Range(0, cols).Select(i => MathF.Cos(i * 0.07f)).ToArray();
        var info = new GgufTensorInfo("synthetic", 2, [cols, rows], DType.Float32, 0);
        fixed (float* p = weights, q = other)
        {
            var a = new Qwen4ExpTensorRef("a", info, (byte*)p);
            var b = new Qwen4ExpTensorRef("b", info, (byte*)q);
            using var first = new Qwen4VulkanProjection(gpu, a, scratch);
            using var second = new Qwen4VulkanProjection(gpu, b, scratch);
            using var dedicated = new Qwen4VulkanProjection(gpu, b);
            Assert.Equal(1, scratch.WorkspaceCount);
            float[] actual = new float[rows], expected = new float[rows];
            first.Project(input, actual);
            float[] firstExpected = (float[])actual.Clone(), secondActual = new float[rows];
            Assert.True(first.TryProjectPair(second, input, actual, secondActual));
            Assert.Equal(firstExpected, actual);
            dedicated.Project(input, expected);
            Assert.Equal(expected, secondActual);
            Assert.False(first.TryProjectPair(dedicated, input, actual, secondActual));
            second.Project(input, actual);
            Assert.Equal(expected, actual);
            first.Dispose();
            second.Project(input, actual);
            Assert.Equal(expected, actual);
            second.Reload(a);
            second.Project(input, actual);
            using var reference = new Qwen4VulkanProjection(gpu, a);
            reference.Project(input, expected);
            Assert.Equal(expected, actual);
            var wrong = new Qwen4ExpTensorRef("wrong", info with { Dimensions = [rows, cols] }, (byte*)p);
            Assert.Throws<ArgumentException>(() => second.Reload(wrong));
            Assert.Throws<InvalidOperationException>(() => { _ = second.DeviceOutput; });
            Assert.Equal(1, scratch.WorkspaceCount);
            scratch.Dispose();
            Assert.Throws<ObjectDisposedException>(() => second.Project(input, actual));
        }
    }
}
