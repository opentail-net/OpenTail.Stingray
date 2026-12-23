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
        Assert.Equal(before + 1, vk.LiveBufferCount); // the recorded work may still read it
        vk.EndBatch();
        Assert.Equal(before, vk.LiveBufferCount);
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
