using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// The picture models' quantized GEMM against the full-precision tiled kernel (<c>SgemmQuant</c>, same rows zero-padded to 128).
/// Up to 16 rows the small-M kernel runs, which accumulates in the same order and must agree bit for bit; above that the
/// half-precision kernel runs where the device has it, and must stay within 2e-3 (relative rms). Nothing may be written past
/// the last row. Synthetic data, no model files; skips without a Vulkan device.
/// </summary>
public sealed class VulkanSgemmQuantSmallMTests
{
    private static VulkanBackend? TryCreateVulkan()
    {
        try { return new VulkanBackend(); }
        catch { return null; }
    }

    // Block bytes and the offset of the two fp16 scale fields that must stay finite for random payload bytes.
    private static (int blockBytes, int[] halfOffsets) Layout(DType dt) => dt switch
    {
        DType.Q4_0 => (144, [.. Enumerable.Range(0, 8).Select(i => i * 18)]),   // 8 blocks of 32
        DType.Q3_K => (110, [108]),
        DType.Q4_K => (144, [0, 2]),
        DType.Q5_K => (176, [0, 2]),
        _ => throw new ArgumentOutOfRangeException(nameof(dt)),
    };

    [Theory]
    [InlineData(DType.Q4_0, 3840, 1000)]
    [InlineData(DType.Q3_K, 3072, 3072)]
    [InlineData(DType.Q3_K, 12288, 768)]   // long K, as the Qwen MLP-down projection
    [InlineData(DType.Q4_K, 3072, 1000)]   // N not a multiple of the 64-row tile
    [InlineData(DType.Q5_K, 1024, 512)]
    public void EveryRowCount_MatchesTheFullPrecisionKernel(DType dtype, int k, int n)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_VK_QGEMM_SMALLM") != "0",
            "small-M path disabled by STINGRAY_VK_QGEMM_SMALLM=0");
        Assert.SkipUnless(vk!.SupportsQuantizedSgemm, "backend has no quantized Sgemm");

        var (blockBytes, halfOffsets) = Layout(dtype);
        var rnd = new Random(1234);
        long bytes = (long)n * (k / 256) * blockBytes;
        var raw = new byte[bytes];
        rnd.NextBytes(raw);
        for (long b = 0; b < bytes; b += blockBytes)
            foreach (int off in halfOffsets) { raw[b + off] = 0x00; raw[b + off + 1] = 0x3C; }   // fp16 1.0
        var weights = vk.UploadRaw(raw, TensorShape.D2(n, k), dtype);

        foreach (int m in new[] { 2, 5, 12, 16, 17, 32, 33, 64, 65, 128 })
        {
            var act = new float[128 * k];                                   // rows >= m stay zero
            for (int i = 0; i < m * k; i++) act[i] = (float)(rnd.NextDouble() - 0.5);
            var a = vk.Upload(act, TensorShape.D2(128, k), exact: true);
            var cSmall = vk.Upload(new float[128 * n], TensorShape.D2(128, n), exact: true);
            var cLarge = vk.Upload(new float[128 * n], TensorShape.D2(128, n), exact: true);

            vk.Sgemm(cSmall, a, weights, m, k, n);               // small-M kernel (fp32) up to 16 rows, the fp16 kernel above
            vk.SgemmQuant(cLarge, a, weights, 128, k, n, dtype); // always fp32
            vk.Synchronize();

            var small = new float[128 * n]; var large = new float[128 * n];
            vk.Download(cSmall, small); vk.Download(cLarge, large);
            bool exact = m <= (vk.HasShaderFloat16Int8 ? 16 : 32);
            double error = 0, total = 0;
            for (int i = 0; i < m * n; i++)
            {
                error += Math.Pow((double)small[i] - large[i], 2); total += (double)large[i] * large[i];
                Assert.False(float.IsNaN(small[i]) || float.IsInfinity(small[i]), $"{dtype} M={m}: non-finite at {i}");
                if (exact) Assert.True(small[i] == large[i], $"{dtype} K={k} N={n} M={m}: element {i} differs ({small[i]} vs {large[i]})");
            }
            Assert.True(Math.Sqrt(error / total) < 2e-3, $"{dtype} K={k} N={n} M={m}: relative error {Math.Sqrt(error / total):E2}");
            for (int i = m * n; i < small.Length; i++) Assert.True(small[i] == 0f, $"{dtype} M={m}: wrote past the last row at {i}");
            vk.Free(a); vk.Free(cSmall); vk.Free(cLarge);
        }
        vk.Free(weights);
    }
}
