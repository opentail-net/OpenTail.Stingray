using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using VulkanBackend = OpenTail.Stingray.Vulkan.VulkanBackend;

namespace OpenTail.Stingray.Tests.Vulkan;

/// <summary>
/// A tensor gives its memory back when it is disposed. Until 2026-12-23 <see cref="Tensor.Dispose"/> did nothing, so every
/// <c>using var x = backend.Upload(...)</c> in the picture and voice models kept its buffer until the backend itself was closed.
/// </summary>
public sealed class VulkanTensorLifetimeTests : HeavyTestBase
{
    [Fact]
    public void Dispose_FreesTheBuffer_InAndOutsideABatch()
    {
        using var vk = Create();
        int before = vk.LiveBufferCount;
        using (vk.Upload(new float[1000], TensorShape.D1(1000)))
        using (vk.Allocate(TensorShape.D1(1000)))
            Assert.Equal(before + 2, vk.LiveBufferCount);
        Assert.Equal(before, vk.LiveBufferCount);

        vk.BeginBatch();
        vk.Allocate(TensorShape.D1(64)).Dispose();
        vk.EndBatch();
        Assert.Equal(before, vk.LiveBufferCount);
    }

    /// <summary>Uploads travel in pieces of 64 MB; 131 MB and three bytes cross two borders and end inside a 32-bit word.</summary>
    [Fact]
    public void ALargeUpload_ArrivesWhole()
    {
        using var vk = Create();
        var data = new byte[(131 << 20) + 3];
        new Random(7).NextBytes(data);
        using var stored = vk.UploadRaw(data, TensorShape.D1(data.Length), DType.Q8_0);
        var back = new byte[data.Length];
        vk.DownloadFp8(stored, back);
        Assert.True(data.AsSpan().SequenceEqual(back));
    }

    [Fact]
    public void ABatch_ReusesTheBuffersItHasFreed()
    {
        using var vk = Create();
        const int n = 1 << 20;
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = i % 97;
        var current = vk.Upload(data, TensorShape.D1(n));
        long before = (long)vk.LiveDeviceLocalBytes;

        vk.BeginBatch();
        for (int step = 0; step < 16; step++)
        {
            var next = vk.Allocate(TensorShape.D1(n));
            vk.RecordComputeCopy(next, current);
            vk.ScaleInPlace(next, 2f);
            vk.Free(current);
            current = next;
        }
        long grown = (long)vk.LiveDeviceLocalBytes - before;
        vk.EndBatch();

        var result = new float[n];
        vk.Download(current, result);
        for (int i = 0; i < n; i++) Assert.Equal(data[i] * 65536f, result[i]);
        Assert.InRange(grown, 0, 2L * n * sizeof(float)); // sixteen tensors, but never more than three at a time
    }

    [Fact]
    public void ABatch_ReusesTheBuffersItHasFreed()
    {
        using var vk = Create();
        const int n = 1 << 20;
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = i % 97;
        var current = vk.Upload(data, TensorShape.D1(n));
        long before = (long)vk.LiveDeviceLocalBytes;

        vk.BeginBatch();
        for (int step = 0; step < 16; step++)
        {
            var next = vk.Allocate(TensorShape.D1(n));
            vk.RecordComputeCopy(next, current);
            vk.ScaleInPlace(next, 2f);
            vk.Free(current);
            current = next;
        }
        long grown = (long)vk.LiveDeviceLocalBytes - before;
        vk.EndBatch();

        var result = new float[n];
        vk.Download(current, result);
        for (int i = 0; i < n; i++) Assert.Equal(data[i] * 65536f, result[i]);
        Assert.InRange(grown, 0, 2L * n * sizeof(float)); // sixteen tensors, but never more than three at a time
    }

    [Fact]
    public void FreeingTwice_IsHarmless_AndAViewFreesNothing()
    {
        using var vk = Create();
        foreach (IComputeBackend backend in new IComputeBackend[] { vk, new CpuBackend() })
        {
            var data = new float[] { 1, 2, 3 };
            var tensor = backend.Upload(data, TensorShape.D1(3));
            new Tensor(TensorShape.D1(2), DType.Float32, tensor.Handle).Dispose();
            var back = new float[3];
            backend.Download(tensor, back);
            Assert.Equal(data, back);

            backend.Free(tensor);
            backend.Free(tensor);
            tensor.Dispose();
        }
    }

    private static VulkanBackend Create()
    {
        try { return new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); throw; }
    }
}
