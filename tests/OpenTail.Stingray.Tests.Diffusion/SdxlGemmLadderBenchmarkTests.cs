using System.Diagnostics;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic for the SDXL base performance pass (1.6): throughput of the production GEMM shapes of the 1024 x 1024 UNet on
// Vulkan, in the same mixed path the UNet uses (FP32 activations, FP16 weights, Sgemm). Compare with the isolated SgemmF16
// figure recorded for this iGPU (about 611 GFLOP/s, docs/4-performance/diffusion/diffusion-performance.md).
public sealed class SdxlGemmLadderBenchmarkTests : HeavyTestBase
{
    private static void BenchOne(VulkanBackend backend, string label, int m, int k, int n)
    {
        var rng = new Random(m * 31 + k * 17 + n);
        var a = new float[m * k];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        var wHalf = new Half[n * k];
        for (int i = 0; i < wHalf.Length; i++) wHalf[i] = (Half)(rng.NextDouble() * 2 - 1);

        var aGpu = backend.Upload(a, TensorShape.D2(m, k), exact: true);
        var wGpu = backend.UploadHalf(wHalf, TensorShape.D2(n, k));
        var cGpu = backend.Allocate(TensorShape.D2(m, n));
        try
        {
            backend.Sgemm(cGpu, aGpu, wGpu, m, k, n); // warm: pipeline compile
            backend.Synchronize();

            double bestMs = double.MaxValue;
            for (int trial = 0; trial < 3; trial++)
            {
                var sw = Stopwatch.StartNew();
                backend.Sgemm(cGpu, aGpu, wGpu, m, k, n);
                backend.Synchronize();
                sw.Stop();
                bestMs = Math.Min(bestMs, sw.Elapsed.TotalMilliseconds);
            }

            double gflop = 2.0 * m * k * n / 1e9;
            Console.WriteLine($"[SdxlGemm] {label} [{m}x{k}x{n}] best={bestMs:F2} ms, {gflop:F2} GFLOP -> {gflop / (bestMs / 1000.0):F1} GFLOP/s");
        }
        finally
        {
            backend.Free(aGpu);
            backend.Free(wGpu);
            backend.Free(cGpu);
        }
    }

    [Fact]
    public void SdxlUNet1024_ProductionShapes_Throughput()
    {
        using var backend = new VulkanBackend();
        // Level 1 (64 x 64 tokens, 640 channels) and level 2 (32 x 32 tokens, 1280 channels) of the SDXL UNet.
        BenchOne(backend, "L1 attn proj", 4096, 640, 640);
        BenchOne(backend, "L1 FF in (GEGLU 2x2560)", 4096, 640, 5120);
        BenchOne(backend, "L1 FF out", 4096, 2560, 640);
        BenchOne(backend, "L2 attn proj", 1024, 1280, 1280);
        BenchOne(backend, "L2 FF in (GEGLU 2x5120)", 1024, 1280, 10240);
        BenchOne(backend, "L2 FF out", 1024, 5120, 1280);
    }
}
