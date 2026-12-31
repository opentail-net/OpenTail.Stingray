using System.Buffers.Binary;
using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic (2026-12-31, the next performance item for the approved Krea-2 Turbo, which runs Q4_K_M weights): throughput of the
// Krea-2 block products on Vulkan with the quantized weights the picture really uses (Sgemm, FP32 activations, Q4_K B operand), and
// the same shapes with FP16 weights for comparison. Shapes: hidden 6144, 48 query heads and 12 key/value heads of 128, MLP 16384,
// about 1280 rows (a 512 x 512 picture with its text). Random blocks with small scales: the timing does not depend on the values.
public sealed class KreaQ4KGemmLadderBenchmarkTests : HeavyTestBase
{
    private const int BlockValues = 256, BlockBytes = 144;

    private static byte[] RandomQ4K(int rows, int cols, Random rng)
    {
        int blocks = rows * (cols / BlockValues);
        var data = new byte[blocks * BlockBytes];
        for (int b = 0; b < blocks; b++)
        {
            var block = data.AsSpan(b * BlockBytes, BlockBytes);
            BinaryPrimitives.WriteUInt16LittleEndian(block[0..2], (ushort)BitConverter.HalfToUInt16Bits((Half)0.02f));   // d
            BinaryPrimitives.WriteUInt16LittleEndian(block[2..4], (ushort)BitConverter.HalfToUInt16Bits((Half)0.01f));   // dmin
            rng.NextBytes(block[4..]);
        }
        return data;
    }

    private static void BenchQ4K(VulkanBackend backend, string label, int m, int k, int n)
    {
        var rng = new Random(m * 31 + k * 17 + n);
        var a = new float[m * k];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        var weights = RandomQ4K(n, k, rng);

        var aGpu = backend.Upload(a, TensorShape.D2(m, k), exact: true);
        var wGpu = backend.UploadRaw(weights, TensorShape.D2(n, k), DType.Q4_K);
        var cGpu = backend.Allocate(TensorShape.D2(m, n));
        try
        {
            backend.Sgemm(cGpu, aGpu, wGpu, m, k, n); // warm: pipeline compile and weight residency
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
            Console.WriteLine($"[KreaQ4K] {label} [{m}x{k}x{n}] best={bestMs:F2} ms, {gflop:F2} GFLOP -> {gflop / (bestMs / 1000.0):F1} GFLOP/s");
        }
        finally
        {
            backend.Free(aGpu);
            backend.Free(wGpu);
            backend.Free(cGpu);
        }
    }

    private static void BenchF16(VulkanBackend backend, string label, int m, int k, int n)
    {
        var rng = new Random(m * 13 + k * 7 + n);
        var a = new float[m * k];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        var wHalf = new Half[n * k];
        for (int i = 0; i < wHalf.Length; i++) wHalf[i] = (Half)(rng.NextDouble() * 2 - 1);

        var aGpu = backend.Upload(a, TensorShape.D2(m, k), exact: true);
        var wGpu = backend.UploadHalf(wHalf, TensorShape.D2(n, k));
        var cGpu = backend.Allocate(TensorShape.D2(m, n));
        try
        {
            backend.Sgemm(cGpu, aGpu, wGpu, m, k, n);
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
            Console.WriteLine($"[KreaF16] {label} [{m}x{k}x{n}] best={bestMs:F2} ms, {gflop:F2} GFLOP -> {gflop / (bestMs / 1000.0):F1} GFLOP/s");
        }
        finally
        {
            backend.Free(aGpu);
            backend.Free(wGpu);
            backend.Free(cGpu);
        }
    }

    [Fact]
    public void Krea2Block_Q4K_AndF16_Throughput()
    {
        using var backend = new VulkanBackend();
        const int m = 1280;
        BenchQ4K(backend, "attn Q and O", m, 6144, 6144);
        BenchQ4K(backend, "attn K and V", m, 6144, 1536);
        BenchQ4K(backend, "MLP gate and up (fused 2x16384)", m, 6144, 32768);
        BenchQ4K(backend, "MLP down", m, 16384, 6144);
        BenchF16(backend, "attn Q and O", m, 6144, 6144);
        BenchF16(backend, "MLP down", m, 16384, 6144);
    }
}
