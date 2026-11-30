using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic for the SDXL base performance pass (1.6): repeated-sample baseline of the production attention call
// (VulkanBackend.MultiHeadAttentionTiled, as AttentionIsland calls it in the UNet) at the 1024 x 1024 UNet's shapes.
// Q, K and V are Float32 tensors, as the UNet's projections produce them. Best and median of 7 timed calls after a warm-up.
public sealed class SdxlAttentionBaselineBenchmarkTests : HeavyTestBase
{
    private static void BenchOne(VulkanBackend backend, string label, int qSeq, int kvSeq, int nHeads, int headDim)
    {
        int c = nHeads * headDim;
        var rng = new Random(qSeq * 13 + kvSeq * 7 + nHeads);
        var q = new float[qSeq * c];
        var k = new float[kvSeq * c];
        var v = new float[kvSeq * c];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);

        var qGpu = backend.Upload(q, TensorShape.D1(q.Length));
        var kGpu = backend.Upload(k, TensorShape.D1(k.Length));
        var vGpu = backend.Upload(v, TensorShape.D1(v.Length));
        try
        {
            var warm = backend.MultiHeadAttentionTiled(qGpu, kGpu, vGpu, qSeq, kvSeq, nHeads, headDim);
            backend.Synchronize();
            backend.Free(warm);

            var times = new double[7];
            for (int t = 0; t < times.Length; t++)
            {
                var sw = Stopwatch.StartNew();
                var o = backend.MultiHeadAttentionTiled(qGpu, kGpu, vGpu, qSeq, kvSeq, nHeads, headDim);
                backend.Synchronize();
                sw.Stop();
                backend.Free(o);
                times[t] = sw.Elapsed.TotalMilliseconds;
            }
            Array.Sort(times);
            double gflop = 4.0 * qSeq * kvSeq * headDim * nHeads / 1e9;
            Console.WriteLine($"[SdxlAttn] {label} q={qSeq} kv={kvSeq} heads={nHeads} d={headDim}: best={times[0]:F2} ms, median={times[3]:F2} ms, {gflop:F2} GFLOP -> {gflop / (times[3] / 1000.0):F1} GFLOP/s (median)");
        }
        finally
        {
            backend.Free(qGpu);
            backend.Free(kGpu);
            backend.Free(vGpu);
        }
    }

    [Fact]
    public void SdxlUNet1024_AttentionBaseline()
    {
        using var backend = new VulkanBackend();
        BenchOne(backend, "L1 self", 4096, 4096, 10, 64);
        BenchOne(backend, "L1 cross", 4096, 77, 10, 64);
        BenchOne(backend, "L2 self", 1024, 1024, 20, 64);
        BenchOne(backend, "L2 cross", 1024, 77, 20, 64);
    }
}
