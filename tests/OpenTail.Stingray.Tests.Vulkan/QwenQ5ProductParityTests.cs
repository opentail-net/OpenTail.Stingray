using System.Buffers.Binary;
using VulkanBackend = OpenTail.Stingray.Vulkan.VulkanBackend;

namespace OpenTail.Stingray.Tests.Vulkan;

/// <summary>
/// Q5_K products at the row lengths of Qwen-Image 2.1's blocks (4096 and 12288 weights) against a double-precision reference that decodes the same
/// bytes here, on its own. The number of input rows picks the kernel in <c>VulkanBackend.Sgemm</c>, so there is a case for each: one row
/// (<c>MatVecDqQ5K</c>), up to 16 (<c>SgemmQ5KSmall</c>), fewer than four tiles of 64 (<c>SgemmQ5KHalf</c>), and the picture's 1024, whose weights are
/// unpacked to half precision first (<c>UnpackHalfQ5K</c>, then <c>SgemmAheadF16</c>). Rows of more than 8192 weights are unpacked from two tiles on.
/// </summary>
public sealed class QwenQ5ProductParityTests : HeavyTestBase
{
    private const int BlockBytes = 176, BlockWeights = 256;

    [Theory]
    [InlineData(1, 4096, 300, 1e-5)]
    [InlineData(12, 4096, 300, 1e-5)]
    [InlineData(100, 4096, 300, 2e-3)]
    [InlineData(1024, 4096, 300, 2e-3)]
    [InlineData(1000, 12288, 130, 2e-3)]
    public void Product_MatchesTheDoubleReference(int m, int k, int n, double tolerance)
    {
        using var vk = Create();
        var rng = new Random(m * 7 + k * 13 + n);
        byte[] raw = RandomBlocks(n * (k / BlockWeights), rng);
        double[] weights = Decode(raw);
        var act = new float[m * k];
        for (int i = 0; i < act.Length; i++) act[i] = rng.NextSingle() * 2 - 1;

        using var a = vk.Upload(act, TensorShape.D2(m, k), exact: true);
        using var b = vk.UploadRaw(raw, TensorShape.D2(n, k), DType.Q5_K);
        // One row more than the product writes: it must keep its marker.
        var marker = new float[(m + 1) * n];
        Array.Fill(marker, -77f);
        using var alone = vk.Upload(marker, TensorShape.D2(m + 1, n), exact: true);
        using var batched = vk.Upload(marker, TensorShape.D2(m + 1, n), exact: true);
        vk.Sgemm(alone, a, b, m, k, n);
        // As the picture runs it: several products in one batch, which share the scratch buffer of the unpacked weights.
        vk.BeginBatch();
        vk.Sgemm(batched, a, b, m, k, n);
        vk.Sgemm(batched, a, b, m, k, n);
        vk.EndBatch();
        vk.Synchronize();
        float[] got = new float[marker.Length], again = new float[marker.Length];
        vk.Download(alone, got);
        vk.Download(batched, again);

        var want = new double[m * n];
        Parallel.For(0, m, r =>
        {
            for (int c = 0; c < n; c++)
            {
                double sum = 0;
                for (int i = 0; i < k; i++) sum += (double)act[r * k + i] * weights[c * k + i];
                want[r * n + c] = sum;
            }
        });

        double error = 0, total = 0;
        for (int i = 0; i < want.Length; i++) { error += Math.Pow(got[i] - want[i], 2); total += want[i] * want[i]; }
        double relative = Math.Sqrt(error / total);
        Console.WriteLine($"[QwenQ5Parity] [{m} x {k} x {n}] relative error {relative:E2}");
        Assert.True(total > 0);
        Assert.InRange(relative, 0, tolerance);
        for (int i = want.Length; i < got.Length; i++) Assert.Equal(-77f, got[i]);
        Assert.Equal(got, again);
    }

    private static VulkanBackend Create()
    {
        try { return new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
    }

    /// <summary>Random blocks with a different d and dmin each, so that a kernel that reads a neighbour's scales fails.</summary>
    private static byte[] RandomBlocks(int blocks, Random rng)
    {
        var raw = new byte[blocks * BlockBytes];
        rng.NextBytes(raw);
        for (int at = 0; at < raw.Length; at += BlockBytes)
        {
            BinaryPrimitives.WriteHalfLittleEndian(raw.AsSpan(at), (Half)(0.0002f * (0.5f + rng.NextSingle())));
            BinaryPrimitives.WriteHalfLittleEndian(raw.AsSpan(at + 2), (Half)(0.0032f * (0.5f + rng.NextSingle())));
        }
        return raw;
    }

    /// <summary>The block as ggml defines it: fp16 d and dmin, 12 bytes with eight 6-bit scales and eight 6-bit mins, 32 bytes of high bits, 128 bytes of
    /// low nibbles. A weight is d * scale * (nibble + 16 * high bit) - dmin * min.</summary>
    private static double[] Decode(byte[] raw)
    {
        var weights = new double[raw.Length / BlockBytes * BlockWeights];
        for (int block = 0; block * BlockBytes < raw.Length; block++)
        {
            var bytes = raw.AsSpan(block * BlockBytes, BlockBytes);
            double d = (double)BinaryPrimitives.ReadHalfLittleEndian(bytes), dmin = (double)BinaryPrimitives.ReadHalfLittleEndian(bytes[2..]);
            var packed = bytes.Slice(4, 12);
            for (int j = 0; j < BlockWeights; j++)
            {
                int part = j / 32, chunk = j / 64, l = j % 32;
                int scale = part < 4 ? packed[part] & 63 : (packed[part + 4] & 15) | (packed[part - 4] >> 6 << 4);
                int min = part < 4 ? packed[part + 4] & 63 : (packed[part + 4] >> 4) | (packed[part] >> 6 << 4);
                int nibble = (bytes[48 + chunk * 32 + l] >> (part % 2 * 4)) & 15, high = (bytes[16 + l] >> part) & 1;
                weights[block * BlockWeights + j] = d * scale * (nibble + 16 * high) - dmin * min;
            }
        }
        return weights;
    }
}
