using System.Buffers.Binary;
using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

// Diagnostic (2026-12-31): the Qwen-Image 2.1 Turbo block's products with the quantized weights the picture really uses (Q5_K_M), against
// Q4_K and half-precision weights, at the block's own shapes: 1024 image rows, hidden 4096, MLP 12288. Random blocks: the timing does
// not depend on the values. Printed only.
public sealed class QwenImage21QuantProductBenchmarkTests : HeavyTestBase
{
    private const int Values = 256;
    private const int Q4KBytes = 144, Q5KBytes = 176;

    private static byte[] RandomBlocks(int rows, int cols, int blockBytes, Random rng)
    {
        int blocks = rows * (cols / Values);
        var data = new byte[blocks * blockBytes];
        for (int b = 0; b < blocks; b++)
        {
            var block = data.AsSpan(b * blockBytes, blockBytes);
            BinaryPrimitives.WriteUInt16LittleEndian(block[0..2], (ushort)BitConverter.HalfToUInt16Bits((Half)0.02f));   // d
            BinaryPrimitives.WriteUInt16LittleEndian(block[2..4], (ushort)BitConverter.HalfToUInt16Bits((Half)0.01f));   // dmin
            rng.NextBytes(block[4..]);
        }
        return data;
    }

    private static float[] RandomValues(int n, int seed)
    {
        var rng = new Random(seed);
        var values = new float[n];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        return values;
    }

    private static double Best(Action product, VulkanBackend backend)
    {
        product();
        backend.Synchronize();
        double best = double.MaxValue;
        for (int trial = 0; trial < 3; trial++)
        {
            var sw = Stopwatch.StartNew();
            product();
            backend.Synchronize();
            sw.Stop();
            best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
        }
        return best;
    }

    private static void Report(string label, int m, int k, int n, double ms)
    {
        double gflop = 2.0 * m * k * n / 1e9;
        Console.WriteLine($"[QwenQuant] {label} [{m}x{k}x{n}] best={ms:F2} ms, {gflop:F2} GFLOP -> {gflop / (ms / 1000.0):F1} GFLOP/s");
    }

    [Fact]
    public void QwenImage21Block_QuantizedProductsAgainstHalfPrecision()
    {
        using var backend = new VulkanBackend();
        const int m = 1024;
        foreach (var (k, n) in new[] { (4096, 4096), (4096, 12288), (12288, 4096) })
        {
            var a = backend.Upload(RandomValues(m * k, k + n), TensorShape.D2(m, k), exact: true);
            var c = backend.Allocate(TensorShape.D2(m, n));
            var rng = new Random(n * 7 + k);
            var q4 = backend.UploadRaw(RandomBlocks(n, k, Q4KBytes, rng), TensorShape.D2(n, k), DType.Q4_K);
            var q5 = backend.UploadRaw(RandomBlocks(n, k, Q5KBytes, rng), TensorShape.D2(n, k), DType.Q5_K);
            var halves = new Half[n * k];
            for (int i = 0; i < halves.Length; i++) halves[i] = (Half)(rng.NextDouble() * 2 - 1);
            var f16 = backend.UploadHalf(halves, TensorShape.D2(n, k));
            try
            {
                Report("Q4_K", m, k, n, Best(() => backend.Sgemm(c, a, q4, m, k, n), backend));
                Report("Q5_K", m, k, n, Best(() => backend.Sgemm(c, a, q5, m, k, n), backend));
                Report("F16 ", m, k, n, Best(() => backend.Sgemm(c, a, f16, m, k, n), backend));
            }
            finally
            {
                backend.Free(a);
                backend.Free(c);
                backend.Free(q4);
                backend.Free(q5);
                backend.Free(f16);
            }
        }
    }
}
