using System.Diagnostics;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanExpertTileTimingTests
{
    [Fact]
    public void SyntheticBf16ActiveRowsVersusPaddedRows()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_Q4E_TEST_VULKAN_TILE_TIMING") == "1",
            "Opt in to the bounded synthetic Vulkan tile timing.");
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int cols = 1024, hidden = 512, tile = 16, repetitions = 3;
        var owned = new List<Tensor>();
        Tensor Allocate(int count)
        {
            var t = gpu.Allocate(TensorShape.D1(count), exact: true);
            owned.Add(t);
            return t;
        }
        Tensor Weight(int count, float phase)
        {
            var words = Enumerable.Range(0, count)
                .Select(i => (ushort)(BitConverter.SingleToUInt32Bits(0.01f * MathF.Sin(i * 0.017f + phase)) >> 16)).ToArray();
            var bytes = MemoryMarshal.AsBytes(words.AsSpan());
            var t = gpu.UploadRaw(bytes, TensorShape.D1(bytes.Length), DType.BFloat16, exact: true);
            owned.Add(t);
            return t;
        }
        try
        {
            var gateW = Weight(cols * hidden, 0.1f);
            var upW = Weight(cols * hidden, 1.1f);
            var downW = Weight(hidden * cols, 2.1f);
            var input = Allocate(tile * cols);
            var gate = Allocate(tile * hidden);
            var up = Allocate(tile * hidden);
            var output = Allocate(tile * cols);
            float[] data = Enumerable.Range(0, tile * cols).Select(i => MathF.Cos(i * 0.07f)).ToArray();
            gpu.UploadInto(input, data);
            float[] Run(int rows, int readRows)
            {
                gpu.SgemmBf16Full(gate, input, gateW, rows, cols, hidden);
                gpu.SgemmBf16Full(up, input, upW, rows, cols, hidden);
                gpu.SiLuMul(gate, up, rows * hidden);
                gpu.SgemmBf16Full(output, gate, downW, rows, hidden, cols);
                float[] result = new float[readRows * cols];
                gpu.Download(output, result);
                return result;
            }
            foreach (int active in new[] { 1, 4, 8, 16 })
            {
                var reference = Run(tile, active);
                var actual = Run(active, active);
                for (int i = 0; i < actual.Length; i++)
                    Assert.InRange(Math.Abs(actual[i] - reference[i]), 0, 0.0002f);
                double paddedMs = 0, activeMs = 0;
                double Time(int rows)
                {
                    long start = Stopwatch.GetTimestamp();
                    Run(rows, active);
                    return Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                }
                for (int i = 0; i < repetitions; i++)
                {
                    if (i % 2 == 0) { paddedMs += Time(tile); activeMs += Time(active); }
                    else { activeMs += Time(active); paddedMs += Time(tile); }
                }
                string line = $"Qwen4 synthetic BF16 tile active={active}/{tile}: padded={paddedMs / repetitions:F3} ms active={activeMs / repetitions:F3} ms";
                Console.WriteLine(line);
            }
        }
        finally { foreach (var t in owned) gpu.Free(t); }
    }
}
