using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic for the SDXL base performance pass (1.6): throughput of the 3 x 3 convolutions of the 1024 x 1024 UNet's ResBlocks
// on Vulkan, through the same implicit-GEMM call and FP16 weight storage the UNet uses (ConvGpuTensor). Compare with the GEMM
// ladder (SdxlGemmLadderBenchmarkTests): 640 to 1000 GFLOP/s.
public sealed class SdxlConvLadderBenchmarkTests : HeavyTestBase
{
    private static void BenchOne(VulkanBackend backend, string label, int ch, int hw)
    {
        IImageOpsBackend ops = backend;
        const int k = 3;
        var rng = new Random(ch * 31 + hw);
        var x = new float[ch * hw * hw];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var wHalf = new Half[ch * ch * k * k];
        for (int i = 0; i < wHalf.Length; i++) wHalf[i] = (Half)(rng.NextDouble() * 2 - 1);
        var bias = new float[ch];

        var xGpu = backend.Upload(x, TensorShape.D1(x.Length));
        var wGpu = backend.UploadHalf(wHalf, TensorShape.D1(wHalf.Length));
        var bGpu = backend.Upload(bias, TensorShape.D1(bias.Length));
        try
        {
            var warm = ops.Conv2dImplicitGemm(xGpu, wGpu, bGpu, ch, ch, hw, hw, k, -1, 1); // warm: pipeline compile
            backend.Synchronize();
            ops.Free(warm);

            double bestMs = double.MaxValue;
            for (int trial = 0; trial < 3; trial++)
            {
                var sw = Stopwatch.StartNew();
                var y = ops.Conv2dImplicitGemm(xGpu, wGpu, bGpu, ch, ch, hw, hw, k, -1, 1);
                backend.Synchronize();
                sw.Stop();
                ops.Free(y);
                bestMs = Math.Min(bestMs, sw.Elapsed.TotalMilliseconds);
            }

            double gflop = 2.0 * hw * hw * ch * ch * k * k / 1e9;
            Console.WriteLine($"[SdxlConv] {label} [{ch}ch @ {hw}x{hw}, 3x3] best={bestMs:F2} ms, {gflop:F2} GFLOP -> {gflop / (bestMs / 1000.0):F1} GFLOP/s");
        }
        finally
        {
            ops.Free(xGpu);
            ops.Free(wGpu);
            ops.Free(bGpu);
        }
    }

    [Fact]
    public void SdxlUNet1024_ResBlockConvs_Throughput()
    {
        using var backend = new VulkanBackend();
        BenchOne(backend, "level 1 (input 1-2, output 0-2)", 320, 128);
        BenchOne(backend, "level 2 (input 4-5, output 3-5)", 640, 64);
        BenchOne(backend, "level 3 (input 7-8, mid, output 6-8)", 1280, 32);
    }
}
