using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class VulkanUploadStagingTests
{
    [Fact]
    public void RepeatedUploadsPreserveOffsetsAndSurviveTrim()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        using var tensor = gpu.Allocate(TensorShape.D1(32));
        gpu.UploadInto(tensor, Enumerable.Range(0, 32).Select(i => (float)i).ToArray());
        gpu.UploadInto(tensor, [100, 101, 102], 7);
        gpu.ClearRegion(tensor, 12, 4);
        gpu.TrimUploadStaging(0);
        gpu.UploadInto(tensor, [200, 201], 28);
        var actual = new float[32];
        gpu.Download(tensor, actual);
        float[] expected = Enumerable.Range(0, 32).Select(i => (float)i).ToArray();
        new float[] { 100, 101, 102 }.CopyTo(expected, 7);
        Array.Clear(expected, 12, 4);
        new float[] { 200, 201 }.CopyTo(expected, 28);
        Assert.Equal(expected, actual);
        Assert.Throws<ArgumentOutOfRangeException>(() => gpu.UploadInto(tensor, [1, 2], 31));
    }
}
