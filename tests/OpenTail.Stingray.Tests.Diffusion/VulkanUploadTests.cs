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
    [InlineData(7)]
    [InlineData(65)]
    public void JointGqaAndFusedNormRope_MatchExpandedAttention(int rows)
    {
        using var vk = Device();
        const int heads = 4, kvHeads = 2, dim = 128;
        if (!vk.SupportsJointGqa(heads, kvHeads, dim)) Assert.Skip("Joint GQA requires subgroup size >= 16.");
        var rng = new Random(42);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => (float)(rng.NextDouble() * 2 - 1))];
        var qValues = Values(rows * heads * dim);
        var kValues = Values(rows * kvHeads * dim);
        using var q = vk.Upload(qValues, TensorShape.D2(rows, heads * dim));
        using var k = vk.Upload(kValues, TensorShape.D2(rows, kvHeads * dim));
        using var v = vk.Upload(Values(rows * kvHeads * dim), TensorShape.D2(rows, kvHeads * dim));
        using var qRef = vk.Upload(qValues, TensorShape.D2(rows, heads * dim));
        using var kRef = vk.Allocate(TensorShape.D2(rows, heads * dim));
        using var vRef = vk.Allocate(TensorShape.D2(rows, heads * dim));
        using var qs = vk.Upload(Values(dim), TensorShape.D1(dim));
        using var ks = vk.Upload(Values(dim), TensorShape.D1(dim));
        using var cos = vk.Upload(Values(rows * dim / 2), TensorShape.D1(rows * dim / 2));
        using var sin = vk.Upload(Values(rows * dim / 2), TensorShape.D1(rows * dim / 2));
        using var actual = vk.Allocate(TensorShape.D2(rows, heads * dim));
        using var expected = vk.Allocate(TensorShape.D2(rows, heads * dim));
        vk.RepeatInterleaveHeads(kRef, k, rows, kvHeads, heads / kvHeads, dim);
        vk.RepeatInterleaveHeads(vRef, v, rows, kvHeads, heads / kvHeads, dim);
        vk.QKNorm(qRef, kRef, qs, ks, rows, heads, dim);
        vk.Flux2DRoPE(qRef, kRef, cos, sin, 0, rows, heads, dim);
        vk.MultiHeadAttentionTiled(expected, qRef, kRef, vRef, rows, rows, heads, dim);
        vk.HeadNormRope(q, qs, cos, sin, rows, heads, dim, 1e-5f);
        vk.HeadNormRope(k, ks, cos, sin, rows, kvHeads, dim, 1e-5f);
        vk.JointGqa(actual, q, k, v, rows, heads, kvHeads, dim);
        var a = new float[rows * heads * dim];
        var b = new float[a.Length];
        vk.Download(actual, a);
        vk.Download(expected, b);
        float max = a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();
        Assert.True(max < 0.003f, $"Maximum difference {max}");
    }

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
