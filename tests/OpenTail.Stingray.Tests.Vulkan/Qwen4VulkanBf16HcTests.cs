using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanBf16HcTests
{
    [Fact]
    public unsafe void Bf16HcMatchesStoredCpuForDecodeAndTiledPrefill()
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int hc = 2, width = 32, full = hc * width, rank = 32, tokens = 19;
        static ushort[] Weights(int n, float phase) => Enumerable.Range(0, n)
            .Select(i => (ushort)(BitConverter.SingleToUInt32Bits(0.07f * MathF.Sin(i * 0.19f + phase)) >> 16)).ToArray();
        ushort[] down = Weights(rank * full, 0.1f), up = Weights(full * rank, 1.1f), inj = Weights(hc * full, 2.1f);
        float[] residual = Enumerable.Range(0, tokens * full).Select(i => MathF.Sin(i * 0.137f) + 0.13f).ToArray();
        float[] norm = Enumerable.Range(0, full).Select(i => 0.8f + 0.2f * MathF.Cos(i * 0.3f)).ToArray();
        float[] expected = new float[tokens * width], expectedInj = new float[tokens * hc];
        float[] actual = new float[tokens * width], actualInj = new float[tokens * hc];
        float[] xn = new float[full], lo = new float[rank], gate = new float[full], rounded = new float[full];
        static void Match(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
        {
            for (int i = 0; i < expected.Length; i++)
                Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 0.0003f);
        }
        fixed (ushort* d = down, u = up, j = inj)
        {
            var dref = new Qwen4ExpTensorRef("down", new GgufTensorInfo("down", 2, [full, rank], DType.BFloat16, 0), (byte*)d);
            var uref = new Qwen4ExpTensorRef("up", new GgufTensorInfo("up", 2, [rank, full], DType.BFloat16, 0), (byte*)u);
            var jref = new Qwen4ExpTensorRef("inj", new GgufTensorInfo("inj", 2, [full, hc], DType.BFloat16, 0), (byte*)j);
            for (int t = 0; t < tokens; t++)
                Qwen4ExpGatedResidual.MixStored(residual.AsSpan(t * full, full), norm,
                    (byte*)d, DType.BFloat16, (byte*)u, DType.BFloat16, (byte*)j, DType.BFloat16,
                    expected.AsSpan(t * width, width), expectedInj.AsSpan(t * hc, hc),
                    hc, width, rank, 1e-6f, xn, lo, gate, rounded);
            using var ops = new Qwen4VulkanHc(gpu, roundQ8Activations: true);
            Assert.True(ops.TryMixBatch(residual, norm, dref, uref, jref, actual, actualInj, tokens, hc, width, rank, 1e-6f));
            Assert.Equal(tokens, ops.MixCalls);
            Match(expected, actual);
            Match(expectedInj, actualInj);
            Array.Clear(actual); Array.Clear(actualInj);
            for (int t = 0; t < tokens; t++)
                Assert.True(ops.TryMix(residual.AsSpan(t * full, full), norm, dref, uref, jref,
                    actual.AsSpan(t * width, width), actualInj.AsSpan(t * hc, hc), hc, width, rank, 1e-6f));
            Assert.Equal(tokens * 2, ops.MixCalls);
            Match(expected, actual);
            Match(expectedInj, actualInj);
        }
    }
}
