using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Uploads large enough to be written in several parts at once (4 MB each) must arrive whole and in order, with an odd number of bytes too, whether they are
/// copied from memory or written by the caller. Integrated graphics are written directly, other devices through a staging buffer.
/// </summary>
public sealed class VulkanUploadTests
{
    [Theory]
    [InlineData(13)]
    [InlineData((5 << 20) + 7)]
    public void RawParts_ArriveInOrder(int bytes)
    {
        using var vk = Device();
        byte[] expected = new byte[bytes];
        new Random(17).NextBytes(expected);
        using var tensor = vk.UploadRaw(TensorShape.D1(bytes), DType.Q8_0, bytes,
            (first, part) => expected.AsSpan((int)first, part.Length).CopyTo(part));
        byte[] actual = new byte[bytes];
        vk.DownloadFp8(tensor, actual);
        Assert.Equal(expected, actual);
    }

    private static VulkanBackend Device()
    {
        try { return new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1000)]
    [InlineData(2 << 20)]
    [InlineData((5 << 20) + 7)]
    public void HalfPrecisionValues_ArriveInOrder(int count)
    {
        static Half Value(long i) => (Half)(i % 2039);
        using var vk = Device();
        Half[] values = [.. Enumerable.Range(0, count).Select(i => Value(i))];
        void Check(Tensor uploaded, string how)
        {
            Assert.Equal((DType.Float16, (long)count), (uploaded.DType, (long)uploaded.ElementCount));
            var got = new Half[count];
            vk.DownloadHalf(uploaded, got);
            vk.Free(uploaded);
            Assert.True(values.AsSpan().SequenceEqual(got), $"{how}: the values differ");
        }
        Check(vk.UploadHalf(values, TensorShape.D1(count)), "copied");
        Check(vk.UploadHalf(TensorShape.D1(count), (first, part) => { for (int i = 0; i < part.Length; i++) part[i] = Value(first + i); }), "written by the caller");
    }

    [Fact]
    public void Uploads_CountAsDeviceMemory_UntilFreed()
    {
        using var vk = Device();
        long before = vk.LiveDeviceLocalBytes;
        Tensor weights = vk.UploadRaw(new byte[5 << 20], TensorShape.D1(5 << 18), DType.Float32);
        Assert.True(vk.LiveDeviceLocalBytes - before >= 5 << 20, $"{vk.LiveDeviceLocalBytes - before} bytes counted");
        vk.Free(weights);
        Assert.Equal(before, vk.LiveDeviceLocalBytes);
    }

    /// <summary>With a separate graphics card it would destroy the recording, so it is refused on integrated graphics too, where it happens to work.</summary>
    [Fact]
    public void UploadingWhileABatchIsRecorded_IsRefused()
    {
        using var vk = Device();
        vk.BeginBatch();
        Assert.Throws<InvalidOperationException>(() => vk.Upload([1f], TensorShape.D1(1)));
        vk.EndBatch();
        vk.Free(vk.Upload([1f], TensorShape.D1(1)));
    }
}
