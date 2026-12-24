using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary><see cref="DeviceLayers{T}"/>: on integrated graphics the layers are uploaded beside the work of the device, elsewhere all of them at once.</summary>
public sealed class DeviceLayersTests
{
    private static VulkanBackend Device()
    {
        try { return new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
    }

    [Fact]
    public void LayersArriveWhole_WhileTheDeviceComputes()
    {
        using var vk = Device();
        const int Count = 24, Size = 3 << 20;   // 6 MB each, so that every layer is written in two parts
        long before = vk.LiveDeviceLocalBytes;
        using (var layers = new DeviceLayers<Tensor>(vk, Count, i => vk.UploadHalf(TensorShape.D1(Size), (first, part) =>
        {
            for (int k = 0; k < part.Length; k++) part[k] = (Half)((first + k + i) % 1021);
        }), vk.Free))
        {
            Tensor sum = vk.Upload(new float[4096], TensorShape.D1(4096)), one = vk.Upload([.. Enumerable.Repeat(1f, 4096)], TensorShape.D1(4096));
            var got = new Half[Size];
            for (int i = 0; i < Count; i++)
            {
                for (int k = 0; k < 20; k++)
                {
                    vk.BeginBatch();
                    vk.AddInPlace(sum, one);
                    vk.EndBatch();
                }
                vk.DownloadHalf(layers[i], got);
                for (int k = 0; k < Size; k++)
                    if (got[k] != (Half)((k + i) % 1021)) Assert.Fail($"layer {i}, value {k}: {got[k]}");
            }
            var total = new float[4096];
            vk.Download(sum, total);
            Assert.All(total.Distinct(), v => Assert.Equal(20f * Count, v));
            vk.Free(sum);
            vk.Free(one);
        }
        Assert.Equal(before, vk.LiveDeviceLocalBytes);
    }

    [Fact]
    public void AFailedUpload_IsThrownWhereItsLayerIsUsed()
    {
        using var vk = Device();
        Assert.SkipUnless(vk.CanUploadBeside, "Needs integrated graphics");
        var freed = new List<string>();
        using (var layers = new DeviceLayers<string>(vk, 4, i => i < 2 ? $"layer {i}" : throw new InvalidDataException("broken file"), freed.Add))
        {
            Assert.Equal("layer 1", layers[1]);
            Assert.Equal("broken file", Assert.Throws<InvalidDataException>(() => layers[2]).Message);
            Assert.Throws<InvalidDataException>(() => layers[3]);
            Assert.Equal("layer 0", layers[0]);
        }
        Assert.Equal(["layer 0", "layer 1"], freed);
    }

    [Fact]
    public void ComputingBesideTheUploads_IsRefused()
    {
        using var vk = Device();
        Assert.SkipUnless(vk.CanUploadBeside, "Needs integrated graphics");
        Tensor a = vk.Upload(new float[256], TensorShape.D1(256)), b = vk.Upload(new float[256], TensorShape.D1(256));
        using (var layers = new DeviceLayers<string>(vk, 1, _ => { vk.AddInPlace(a, b); return "x"; }, _ => { }))
            Assert.Contains("beside", Assert.Throws<InvalidOperationException>(() => layers[0]).Message);
        vk.AddInPlace(a, b);   // the thread that computes may
        vk.Free(a);
        vk.Free(b);
    }

    [Fact]
    public void Dispose_StopsTheUpload_AndFreesWhatIsThere()
    {
        using var vk = Device();
        Assert.SkipUnless(vk.CanUploadBeside, "Needs integrated graphics");
        int uploaded = 0, freed = 0;
        var layers = new DeviceLayers<string>(vk, 1000, i => { Thread.Sleep(5); uploaded++; return "x"; }, _ => freed++);
        Assert.Equal("x", layers[2]);
        layers.Dispose();
        Assert.InRange(uploaded, 3, 999);
        Assert.Equal(uploaded, freed);
    }

    [Fact]
    public void WithoutThatAbility_TheConstructorUploadsAll()
    {
        using var cpu = new CpuBackend();
        var order = new List<int>();
        using var layers = new DeviceLayers<string>(cpu, 3, i => { order.Add(i); return $"layer {i}"; }, _ => { });
        Assert.Equal([0, 1, 2], order);
        Assert.Equal("layer 2", layers[2]);
        Assert.Throws<NotSupportedException>(() => ((IComputeBackend)cpu).UploadBeside(() => { }));
    }
}
