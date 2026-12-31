using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// <c>VulkanBackend.SgemmQuant</c> (the prefill-sized tiled quantized GEMM: Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0) against the CPU dequantizer with a
/// double-precision accumulation. Synthetic blocks, no model file. M values straddle the small-tile / large-tile cutoff (32) and N is not
/// a multiple of either tile width (64 / 256).
/// </summary>
public sealed class VulkanSgemmQuantEntryTests
{
    private static VulkanBackend? TryCreateVulkan()
    {
        try { return new VulkanBackend(); }
        catch { return null; }
    }

    /// <summary>Bytes of 256 weights and the offsets of the fp16 scales in them, which must stay finite when the rest is random.</summary>
    internal static (int bytes, int[] halves) Layout(DType dt) => dt switch
    {
        DType.Q4_0 => (144, [.. Enumerable.Range(0, 8).Select(i => i * 18)]),   // 8 blocks of 32
        DType.Q3_K => (110, [108]),
        DType.Q4_K => (144, [0, 2]),
        DType.Q5_K => (176, [0, 2]),
        DType.Q6_K => (210, [208]),
        DType.Q8_0 => (272, [.. Enumerable.Range(0, 8).Select(i => i * 34)]),
        _ => throw new ArgumentOutOfRangeException(nameof(dt)),
    };

    [Theory]
    [InlineData(DType.Q4_0, 768)]
    [InlineData(DType.Q4_0, 3840)]
    [InlineData(DType.Q3_K, 768)]
    [InlineData(DType.Q4_K, 768)]
    [InlineData(DType.Q5_K, 768)]
    [InlineData(DType.Q6_K, 768)]
    [InlineData(DType.Q6_K, 2560)]
    [InlineData(DType.Q8_0, 768)]
    [InlineData(DType.Q8_0, 2560)]
    [InlineData(DType.Q4_K, 3072)]
    public void SgemmQuant_MatchesCpuDequant(DType dtype, int k)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");

        const int n = 130;
        var (bytes, halves) = Layout(dtype);
        int blocksPerRow = k / 256;
        var rnd = new Random(4321 + (int)dtype);
        var raw = new byte[(long)n * blocksPerRow * bytes];
        rnd.NextBytes(raw);
        for (long b = 0; b < raw.LongLength; b += bytes)
            foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = 0x3C; }   // fp16 1.0

        // Reference weights, dequantized once on the CPU.
        var w = new float[(long)n * k];
        for (int r = 0; r < n; r++)
            Dequantize.ToFloat32(new ReadOnlySpan<byte>(raw, r * blocksPerRow * bytes, blocksPerRow * bytes),
                w.AsSpan(r * k, k), dtype, k);

        var weights = vk!.UploadRaw(raw, TensorShape.D2(n, k), dtype);
        foreach (int m in new[] { 1, 5, 32, 33, 130 })
        {
            var act = new float[m * k];
            for (int i = 0; i < act.Length; i++) act[i] = (float)(rnd.NextDouble() - 0.5);
            var a = vk.Upload(act, TensorShape.D2(m, k), exact: true);
            var c = vk.Upload(new float[m * n], TensorShape.D2(m, n), exact: true);
            vk.SgemmQuant(c, a, weights, m, k, n);
            vk.Synchronize();
            var gpu = new float[m * n];
            vk.Download(c, gpu);

            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double dot = 0, mag = 0;
                    for (int t = 0; t < k; t++) { double term = (double)act[i * k + t] * w[(long)j * k + t]; dot += term; mag += Math.Abs(term); }
                    float g = gpu[i * n + j];
                    Assert.False(float.IsNaN(g) || float.IsInfinity(g), $"{dtype} M={m} ({i},{j}): non-finite");
                    Assert.True(Math.Abs(g - dot) <= 1e-5 * (mag + 1.0), $"{dtype} K={k} M={m} ({i},{j}): gpu {g} vs cpu {dot} (|terms| {mag})");
                }
            vk.Free(a); vk.Free(c);
        }
        vk.Free(weights);
    }

    /// <summary>Activations far past the fp16 range, as a gated MLP produces, must neither overflow nor lose the small ones.
    /// Z-Image reaches activations of 2.7e5 and outputs of 1e6; its picture came out black while either overflowed (2026-12-23).</summary>
    [Theory]
    [InlineData(DType.Q4_0, 1e5f)]
    [InlineData(DType.Q4_0, 1e6f)]
    [InlineData(DType.Q3_K, 1e6f)]
    [InlineData(DType.Q4_K, 1e6f)]
    [InlineData(DType.Q5_K, 1e6f)]
    [InlineData(DType.Q6_K, 1e6f)]
    [InlineData(DType.Q8_0, 1e6f)]
    public void HugeActivations_StayFiniteAndAccurate(DType dtype, float outlier)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");
        const int n = 130, k = 3840, m = 70;
        var (bytes, halves) = Layout(dtype);
        var rnd = new Random(23);
        var raw = new byte[n * (k / 256) * bytes];
        rnd.NextBytes(raw);
        // Weights up to 2 to 4, so that single products reach 1e6: sub-scales go up to 63 (Q3_K to Q5_K) and 128 (Q6_K).
        byte scale = dtype switch { DType.Q4_0 => 0x34, DType.Q8_0 => 0x28, DType.Q6_K => 0x14, _ => 0x18 };   // fp16 2^-2, 2^-5, 2^-10, 2^-9
        for (int b = 0; b < raw.Length; b += bytes)
            foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = scale; }
        using var weights = vk!.UploadRaw(raw, TensorShape.D2(n, k), dtype);
        var act = new float[m * k];
        for (int i = 0; i < act.Length; i++) act[i] = i % k % 480 == 7 ? outlier : rnd.NextSingle() - 0.5f;
        // The gated form: silu(gate) * value with a large gate is gate * value.
        var gate = new float[m * 2 * k];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < k; j++) { gate[(i * 2 * k) + j] = 100f; gate[(i * 2 * k) + k + j] = act[(i * k) + j] / 100f; }
        using var a = vk.Upload(act, TensorShape.D2(m, k), exact: true);
        using var g = vk.Upload(gate, TensorShape.D2(m, 2 * k), exact: true);
        using var expected = vk.Allocate(TensorShape.D2(m, n));
        using var plain = vk.Allocate(TensorShape.D2(m, n));
        using var gated = vk.Allocate(TensorShape.D2(m, n));
        vk.SgemmQuant(expected, a, weights, m, k, n);
        vk.Sgemm(plain, a, weights, m, k, n);
        vk.SgemmSiluGate(gated, g, weights, m, k, n);
        vk.Synchronize();
        float[] e = new float[m * n], p = new float[m * n], s = new float[m * n];
        vk.Download(expected, e); vk.Download(plain, p); vk.Download(gated, s);
        foreach (var (name, got) in new[] { ("plain", p), ("gated", s) })
        {
            double error = 0, total = 0;
            for (int i = 0; i < e.Length; i++)
            {
                Assert.True(float.IsFinite(got[i]), $"{dtype} {name}: {got[i]} at {i}, expected {e[i]}");
                error += Math.Pow((double)got[i] - e[i], 2); total += (double)e[i] * e[i];
            }
            Assert.True(Math.Sqrt(error / total) < 2e-3, $"{dtype} {name}: relative error {Math.Sqrt(error / total):E2}");
        }
    }

    /// <summary>With many rows the weights are unpacked once into a scratch buffer. In a batch, several such products of different sizes must neither
    /// read a neighbour's weights nor each other's buffer. With 512 outputs or more the gate is worked out once as well, into a second buffer.</summary>
    [Theory]
    [InlineData(DType.Q4_0)]
    [InlineData(DType.Q3_K)]
    [InlineData(DType.Q4_K)]
    [InlineData(DType.Q5_K)]
    [InlineData(DType.Q6_K)]
    [InlineData(DType.Q8_0)]
    public void ManyRowsInABatch_MatchFullPrecision(DType dtype)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");
        const int m = 1600;
        var (bytes, halves) = Layout(dtype);
        var rnd = new Random(37);
        var products = new[] { (n: 130, k: 768), (n: 70, k: 2304), (n: 520, k: 768), (n: 130, k: 768) }.Select(size =>
        {
            var raw = new byte[size.n * (size.k / 256) * bytes];
            rnd.NextBytes(raw);
            for (int b = 0; b < raw.Length; b += bytes)
                foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = 0x3C; }   // fp16 1.0
            var gated = vk!.Upload([.. Enumerable.Range(0, m * 2 * size.k).Select(_ => rnd.NextSingle() - 0.5f)], TensorShape.D2(m, 2 * size.k), exact: true);
            Tensor Output() => vk.Allocate(TensorShape.D2(m, size.n));
            return (size.n, size.k, gated, weights: vk.UploadRaw(raw, TensorShape.D2(size.n, size.k), dtype), plain: vk.Allocate(TensorShape.D2(m, size.k)),
                full: Output(), product: Output(), fused: Output());
        }).ToArray();
        foreach (var x in products)
        {
            vk!.SiluGateMul(x.plain, x.gated, m, x.k);
            vk.SgemmQuant(x.full, x.plain, x.weights, m, x.k, x.n);
        }
        vk!.BeginBatch();
        foreach (var x in products)
        {
            vk.Sgemm(x.product, x.plain, x.weights, m, x.k, x.n);
            vk.SgemmSiluGate(x.fused, x.gated, x.weights, m, x.k, x.n);
        }
        vk.EndBatch();
        foreach (var x in products)
        {
            float[] expected = new float[m * x.n], got = new float[m * x.n];
            vk.Download(x.full, expected);
            foreach (var (name, output) in new[] { ("plain", x.product), ("gated", x.fused) })
            {
                vk.Download(output, got);
                double error = 0, total = 0;
                for (int i = 0; i < got.Length; i++) { error += Math.Pow((double)got[i] - expected[i], 2); total += (double)expected[i] * expected[i]; }
                Assert.True(total > 0 && Math.Sqrt(error / total) < 2e-3, $"{dtype} {name} [{x.n} x {x.k}]: {Math.Sqrt(error / total):E2} from full precision");
            }
        }
    }

    /// <summary>Weights that the kernels which load ahead read packed (Shaders.SgemmAheadQ4K, SgemmAheadQ40) and their SiLU-gated form, at the edges of the tiles: rows and
    /// columns past the last full tile, a row offset into the activations, and spare floats after the product, which must keep their marker.</summary>
    [Theory]
    [InlineData(DType.Q4_K, 17, 256, 1, 0)]
    [InlineData(DType.Q4_0, 17, 256, 1, 0)]
    [InlineData(DType.Q4_K, 64, 768, 128, 0)]
    [InlineData(DType.Q4_0, 64, 768, 128, 0)]
    [InlineData(DType.Q4_K, 65, 256, 129, 0)]
    [InlineData(DType.Q4_0, 65, 256, 129, 0)]
    [InlineData(DType.Q4_K, 300, 768, 700, 0)]
    [InlineData(DType.Q4_0, 300, 768, 700, 0)]
    [InlineData(DType.Q4_K, 300, 512, 127, 3)]
    [InlineData(DType.Q4_0, 300, 512, 127, 3)]
    [InlineData(DType.Q4_K, 577, 256, 260, 0)]
    [InlineData(DType.Q4_0, 577, 256, 260, 0)]
    public void PackedWeights_MatchFullPrecisionAtEveryEdge(DType dtype, int m, int k, int n, int rowOffset)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");
        Assert.SkipUnless(vk!.HasShaderFloat16Int8 && vk.Has16BitStorage, "needs shaderFloat16 and 16-bit storage");
        var (bytes, halves) = Layout(dtype);
        var rnd = new Random(m * 31 + k * 7 + n + rowOffset);
        var raw = new byte[n * (k / 256) * bytes];
        rnd.NextBytes(raw);
        for (int b = 0; b < raw.Length; b += bytes)
            foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = 0x3C; }   // fp16 1.0
        using var weights = vk.UploadRaw(raw, TensorShape.D2(n, k), dtype);
        // The rows before the offset are other rows of the same activations: the product must skip them.
        var act = new float[(rowOffset + m) * k];
        for (int i = 0; i < act.Length; i++) act[i] = rnd.NextSingle() - 0.5f;
        var gate = new float[(rowOffset + m) * 2 * k];
        for (int i = 0; i < gate.Length; i++) gate[i] = rnd.NextSingle() - 0.5f;
        using var a = vk.Upload(act, TensorShape.D2(rowOffset + m, k), exact: true);
        using var g = vk.Upload(gate, TensorShape.D2(rowOffset + m, 2 * k), exact: true);
        // References: the same m rows as tensors of their own, in full precision.
        using var aRef = vk.Upload(act.AsSpan(rowOffset * k), TensorShape.D2(m, k), exact: true);
        using var gRef = vk.Upload(gate.AsSpan(rowOffset * 2 * k), TensorShape.D2(m, 2 * k), exact: true);
        using var gated = vk.Allocate(TensorShape.D2(m, k));
        vk.SiluGateMul(gated, gRef, m, k);
        using var expected = vk.Allocate(TensorShape.D2(m, n));
        using var expectedGated = vk.Allocate(TensorShape.D2(m, n));
        vk.SgemmQuant(expected, aRef, weights, m, k, n);
        vk.SgemmQuant(expectedGated, gated, weights, m, k, n);
        // The outputs, with 8 spare floats after the m x n block that must keep their marker.
        var marker = new float[m * n + 8];
        Array.Fill(marker, -77f);
        using var plain = vk.Upload(marker, TensorShape.D1(marker.Length), exact: true);
        using var fused = vk.Upload(marker, TensorShape.D1(marker.Length), exact: true);
        vk.Sgemm(plain, a, weights, m, k, n, rowOffset * k);
        vk.SgemmSiluGate(fused, g, weights, m, k, n, rowOffset * 2 * k);
        vk.Synchronize();
        float[] e = new float[m * n], eg = new float[m * n], p = new float[marker.Length], f = new float[marker.Length];
        vk.Download(expected, e); vk.Download(expectedGated, eg); vk.Download(plain, p); vk.Download(fused, f);
        foreach (var (name, want, got) in new[] { ("Sgemm", e, p), ("SgemmSiluGate", eg, f) })
        {
            double error = 0, total = 0;
            for (int i = 0; i < want.Length; i++) { error += Math.Pow((double)got[i] - want[i], 2); total += (double)want[i] * want[i]; }
            Assert.True(total > 0 && Math.Sqrt(error / total) < 2e-3, $"{name} [{m} x {k} x {n}, row offset {rowOffset}]: {Math.Sqrt(error / total):E2} from full precision");
            for (int i = want.Length; i < got.Length; i++) Assert.Equal(-77f, got[i]);
        }
    }

    /// <summary>The SiLU-gated kernel against the tiled product of the same precision, and the single-row kernel (fp32) and the tiled
    /// product (fp16 tiles where the device has them) against the full-precision product.</summary>
    [Theory]
    [InlineData(DType.Q4_0)]
    [InlineData(DType.Q4_K)]
    [InlineData(DType.Q6_K)]
    [InlineData(DType.Q8_0)]
    public void SingleRowAndSiluGate_MatchTheTiledProduct(DType dtype)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");
        const int n = 130, k = 768, m = 40;
        var (bytes, halves) = Layout(dtype);
        var rnd = new Random(11);
        var raw = new byte[n * (k / 256) * bytes];
        rnd.NextBytes(raw);
        for (int b = 0; b < raw.Length; b += bytes)
            foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = 0x3C; }   // fp16 1.0
        using var weights = vk!.UploadRaw(raw, TensorShape.D2(n, k), dtype);
        using var gated = vk.Upload([.. Enumerable.Range(0, m * 2 * k).Select(_ => rnd.NextSingle() - 0.5f)], TensorShape.D2(m, 2 * k), exact: true);
        using var plain = vk.Allocate(TensorShape.D2(m, k));
        using var expected = vk.Allocate(TensorShape.D2(m, n));
        using var fused = vk.Allocate(TensorShape.D2(m, n));
        using var full = vk.Allocate(TensorShape.D2(m, n));
        using var single = vk.Allocate(TensorShape.D2(1, n));
        vk.SiluGateMul(plain, gated, m, k);
        vk.Sgemm(expected, plain, weights, m, k, n);
        vk.SgemmSiluGate(fused, gated, weights, m, k, n);
        vk.SgemmQuant(full, plain, weights, m, k, n);
        vk.Sgemm(single, plain, weights, 1, k, n);
        vk.Synchronize();
        float[] e = new float[m * n], f = new float[m * n], reference = new float[m * n], one = new float[n];
        vk.Download(expected, e); vk.Download(fused, f); vk.Download(single, one); vk.Download(full, reference);
        float size = e.Max(MathF.Abs);
        Assert.True(size > 0.1f);
        for (int i = 0; i < e.Length; i++) Assert.Equal(e[i], f[i], size * 1e-5f);
        for (int i = 0; i < n; i++) Assert.Equal(reference[i], one[i], size * 1e-5f);
        double error = 0, total = 0;
        for (int i = 0; i < e.Length; i++) { error += Math.Pow((double)e[i] - reference[i], 2); total += (double)reference[i] * reference[i]; }
        Assert.True(Math.Sqrt(error / total) < 2e-3, $"{dtype}: tiled product is {Math.Sqrt(error / total):E2} from full precision");
    }

    /// <summary>Several products of one input at once are the products one by one, whatever kernels their weights and rows go to.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(9)]
    [InlineData(130)]
    public void ProductsOfOneInput_AreTheSameAsOneByOne(int m)
    {
        using var vk = TryCreateVulkan();
        Assert.SkipUnless(vk != null, "no Vulkan device");
        const int k = 512;
        var rng = new Random(5);
        var x = new float[m * k];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() * 2 - 1;
        var input = vk!.Upload(x, TensorShape.D2(m, k), exact: true);
        var weights = new List<(Tensor Weights, int N)>();
        foreach (var (dtype, n) in new[] { (DType.Q4_K, 256), (DType.Q6_K, 64), (DType.Q4_0, 200), (DType.Q4_K, 40) })
        {
            var (bytes, halves) = Layout(dtype);
            var raw = new byte[n * (k / 256) * bytes];
            rng.NextBytes(raw);
            for (int b = 0; b < raw.Length; b += bytes)
                foreach (int h in halves) { raw[b + h] = 0x00; raw[b + h + 1] = 0x14; }   // fp16 2^-10
            weights.Add((vk.UploadRaw(raw, TensorShape.D2(n, k), dtype), n));
        }
        var one = weights.Select(w => vk.Allocate(TensorShape.D2(m, w.N))).ToArray();
        var each = weights.Select(w => vk.Allocate(TensorShape.D2(m, w.N))).ToArray();
        for (int i = 0; i < one.Length; i++) vk.Sgemm(one[i], input, weights[i].Weights, m, k, weights[i].N);
        vk.SgemmEach(input, m, k, weights.Select((w, i) => (each[i], w.Weights, w.N)).ToArray());
        for (int i = 0; i < one.Length; i++)
        {
            float[] want = new float[m * weights[i].N], got = new float[want.Length];
            vk.Download(one[i], want);
            vk.Download(each[i], got);
            Assert.Equal(want, got);
            Assert.All(got, v => Assert.True(float.IsFinite(v)));
            Assert.Contains(got, v => v != 0f);
        }
        foreach (var t in one.Concat(each).Concat(weights.Select(w => w.Weights)).Append(input)) vk.Free(t);
    }
}
