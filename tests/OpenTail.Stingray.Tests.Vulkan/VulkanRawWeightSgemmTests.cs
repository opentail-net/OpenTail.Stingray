using VulkanBackend = OpenTail.Stingray.Vulkan.VulkanBackend;

namespace OpenTail.Stingray.Tests.Vulkan;

/// <summary>
/// The tiled product of the picture, video and audio networks (<c>Shaders.SgemmTileBody</c>) with fp16, raw bf16 and raw fp8-E4M3 weights,
/// against a double-precision reference on the same weights. In half precision the products round at about 1e-3 of the output; without
/// shaderFloat16 the bf16 and fp8 forms run in fp32 and only the order of the sums differs. Row lengths that are not a multiple of 4 or
/// 32 take the element-by-element loaders; M and N are not tile multiples.
/// </summary>
public sealed class VulkanRawWeightSgemmTests : HeavyTestBase
{
    public enum Weights { Fp16, Bf16, Fp8 }

    public static TheoryData<Weights, int, int, int> Shapes()
    {
        var data = new TheoryData<Weights, int, int, int>();
        foreach (var w in Enum.GetValues<Weights>())
            foreach (var (m, k, n) in new[] { (37, 256, 300), (130, 1024, 520), (5, 67, 19), (65, 36, 129), (1, 320, 1280), (70, 31, 3), (64, 32, 128), (300, 96, 129), (17, 64, 700) })
                data.Add(w, m, k, n);
        return data;
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void HalfPrecision_IsCloseToTheReference(Weights kind, int m, int k, int n)
    {
        using var vk = Create();
        Assert.SkipUnless(vk.HasShaderFloat16Int8, "no shaderFloat16 on this device");
        Assert.InRange(Error(vk, kind, m, k, n, 1f, siluGate: false), 0, 2e-3);
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void FullPrecision_MatchesTheReference(Weights kind, int m, int k, int n)
    {
        Assert.SkipWhen(kind == Weights.Fp16, "fp16 weights are only uploaded where shaderFloat16 exists");
        using var vk = Create();
        // What a device without shaderFloat16 runs.
        typeof(VulkanBackend).GetProperty(nameof(VulkanBackend.HasShaderFloat16Int8))!.SetValue(vk, false);
        Assert.InRange(Error(vk, kind, m, k, n, 1f, siluGate: false), 0, 1e-5);
    }

    [Theory]
    [InlineData(Weights.Fp16, 37, 256, 300)]
    [InlineData(Weights.Fp16, 70, 67, 19)]
    [InlineData(Weights.Fp16, 300, 96, 700)]
    [InlineData(Weights.Bf16, 37, 256, 300)]
    [InlineData(Weights.Bf16, 70, 67, 19)]
    public void SiluGate_IsCloseToTheReference(Weights kind, int m, int k, int n)
    {
        using var vk = Create();
        Assert.SkipUnless(vk.HasShaderFloat16Int8, "no shaderFloat16 on this device");
        Assert.InRange(Error(vk, kind, m, k, n, 1f, siluGate: true), 0, 2e-3);
    }

    /// <summary>AMD's driver rounds fp16 toward zero unless asked, which made every product 0.03% too small (SpirvFloat16Rounding).</summary>
    [Theory]
    [InlineData(Weights.Fp16)]
    [InlineData(Weights.Bf16)]
    [InlineData(Weights.Fp8)]
    public void HalfPrecision_IsNotSmallerOnAverage(Weights kind)
    {
        using var vk = Create();
        Assert.SkipUnless(vk.HasShaderFloat16Int8 && vk.RoundsFloat16ToNearest, "this device cannot round fp16 to nearest");
        Error(vk, kind, 256, 1024, 512, 1f, siluGate: false, out double bias);
        Assert.InRange(bias, -5e-5, 5e-5);
    }

    /// <summary>Z-Image's gated layers reach activations of 2.7e5 and outputs of 1e6, past fp16's 65504.</summary>
    [Theory]
    [InlineData(Weights.Fp16)]
    [InlineData(Weights.Bf16)]
    [InlineData(Weights.Fp8)]
    public void HugeActivations_StayFiniteAndAccurate(Weights kind)
    {
        using var vk = Create();
        Assert.InRange(Error(vk, kind, 70, 1024, 130, 3e5f, siluGate: false), 0, 2e-3);
    }

    private static VulkanBackend Create()
    {
        try { return new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
    }

    /// <summary>Root-mean-square error of the product over that of the output, with activations up to <paramref name="size"/>.</summary>
    private static double Error(VulkanBackend vk, Weights kind, int m, int k, int n, float size, bool siluGate)
        => Error(vk, kind, m, k, n, size, siluGate, out _);

    private static double Error(VulkanBackend vk, Weights kind, int m, int k, int n, float size, bool siluGate, out double bias)
    {
        var rng = new Random(m * 7 + k * 13 + n);
        int aCols = siluGate ? 2 * k : k;
        var a = new float[m * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * size;

        var weights = new float[n * k];
        Tensor b;
        if (kind == Weights.Fp8)
        {
            // Every byte except the two NaN encodings: subnormals, zero, signs and the largest exponents.
            var bytes = new byte[weights.Length];
            for (int i = 0; i < bytes.Length; i++)
            {
                do bytes[i] = (byte)rng.Next(256); while ((bytes[i] & 0x7F) == 0x7F);
                weights[i] = E4M3(bytes[i]);
            }
            // With activations of 3e5 the sums of 32 products would pass 8.4e6, which no network does.
            if (size > 1f) for (int i = 0; i < bytes.Length; i++) { bytes[i] = (byte)(bytes[i] & 0xBF); weights[i] = E4M3(bytes[i]); }
            b = vk.UploadFp8(bytes, TensorShape.D2(n, k));
        }
        else
        {
            for (int i = 0; i < weights.Length; i++) weights[i] = (float)((rng.NextDouble() * 2 - 1) * (i % 101 == 0 ? 3.0 : 0.05));
            if (kind == Weights.Fp16)
            {
                var half = new Half[weights.Length];
                for (int i = 0; i < half.Length; i++) { half[i] = (Half)weights[i]; weights[i] = (float)half[i]; }
                b = vk.UploadHalf(half, TensorShape.D2(n, k));
            }
            else
            {
                var bits = new ushort[weights.Length];
                for (int i = 0; i < bits.Length; i++)
                {
                    bits[i] = (ushort)(BitConverter.SingleToUInt32Bits(weights[i]) >> 16);
                    weights[i] = BitConverter.UInt32BitsToSingle((uint)bits[i] << 16);
                }
                b = vk.UploadBf16(bits, TensorShape.D2(n, k));
            }
        }

        using var ta = vk.Upload(a, TensorShape.D2(m, aCols), exact: true);
        using var tb = b;
        // One row more than the product writes: a tile must not run past its last row.
        var canary = new float[(m + 1) * n];
        Array.Fill(canary, -77f);
        using var tc = vk.Upload(canary, TensorShape.D2(m + 1, n), exact: true);
        if (siluGate) vk.SgemmSiluGate(tc, ta, tb, m, k, n); else vk.Sgemm(tc, ta, tb, m, k, n);
        var got = new float[canary.Length];
        vk.Download(tc, got);
        for (int i = 0; i < n; i++) Assert.Equal(-77f, got[m * n + i]);

        double num = 0, den = 0, growth = 0, total = 0;
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++)
            {
                double sum = 0;
                for (int i = 0; i < k; i++)
                {
                    double x = a[r * aCols + i];
                    if (siluGate) x = x / (1 + Math.Exp(-x)) * a[r * aCols + k + i];
                    sum += x * weights[c * k + i];
                }
                double e = got[r * n + c] - sum;
                num += e * e;
                den += sum * sum;
                growth += Math.Abs(got[r * n + c]) - Math.Abs(sum);
                total += Math.Abs(sum);
            }
        Assert.True(double.IsFinite(num) && den > 0);
        bias = growth / total;
        return Math.Sqrt(num / den);
    }

    private static float E4M3(byte b)
    {
        int e = (b >> 3) & 0xF, m = b & 7;
        float v = e == 0 ? m / 512f : (1 + m / 8f) * MathF.Pow(2, e - 7);
        return (b & 0x80) != 0 ? -v : v;
    }
}
