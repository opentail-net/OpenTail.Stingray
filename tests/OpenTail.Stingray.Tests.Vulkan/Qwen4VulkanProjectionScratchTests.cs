using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanProjectionScratchTests
{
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
            second.Project(input, actual);
            dedicated.Project(input, expected);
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
