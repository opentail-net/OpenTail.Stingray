using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Engine.Verification;
using OpenTail.Stingray.Vulkan;
using System.Diagnostics;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanProjectionScratchTests
{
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
