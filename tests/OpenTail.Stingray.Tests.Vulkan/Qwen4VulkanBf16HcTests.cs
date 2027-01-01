using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Vulkan;

public sealed class Qwen4VulkanBf16HcTests
{
    [Theory]
    [InlineData(false, false, false, false)]
    [InlineData(true, true, true, false)]
    [InlineData(false, true, true, false)]
    [InlineData(true, false, false, false)]
    [InlineData(false, false, false, true)]
    [InlineData(true, true, true, true)]
    public unsafe void StoredHcMatchesCpuForDecodeAndTiledPrefill(bool downQ8, bool upQ8, bool injectQ8, bool contiguous)
    {
        VulkanBackend? device;
        try { device = new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip("Vulkan unavailable: " + ex.Message); return; }
        using var gpu = device;
        const int hc = 2, width = 32, full = hc * width, rank = 32, tokens = 19;
        static byte[] Weights(int n, float phase, bool q8)
        {
            if (!q8)
            {
                var words = Enumerable.Range(0, n)
                    .Select(i => (ushort)(BitConverter.SingleToUInt32Bits(0.07f * MathF.Sin(i * 0.19f + phase)) >> 16)).ToArray();
                return System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
            }
            byte[] bytes = new byte[n / 32 * 34];
            for (int block = 0; block < n / 32; block++)
            {
                int at = block * 34;
                BitConverter.TryWriteBytes(bytes.AsSpan(at, 2), BitConverter.HalfToUInt16Bits((Half)0.0006f));
                for (int i = 0; i < 32; i++)
                    bytes[at + 2 + i] = unchecked((byte)(sbyte)(100 * MathF.Sin((block * 32 + i) * 0.19f + phase)));
            }
            return bytes;
        }
        byte[] down = Weights(rank * full, 0.1f, downQ8), up = Weights(full * rank, 1.1f, upQ8), inj = Weights(hc * full, 2.1f, injectQ8);
        DType dt = downQ8 ? DType.Q8_0 : DType.BFloat16, ut = upQ8 ? DType.Q8_0 : DType.BFloat16,
            jt = injectQ8 ? DType.Q8_0 : DType.BFloat16;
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
        byte[] joined = [.. down, .. inj];
        fixed (byte* d0 = down, u = up, j0 = inj, both = joined)
        {
            byte* d = contiguous ? both : d0;
            byte* j = contiguous ? both + down.Length : j0;
            var dref = new Qwen4ExpTensorRef("down", new GgufTensorInfo("down", 2, [full, rank], dt, 0), d);
            var uref = new Qwen4ExpTensorRef("up", new GgufTensorInfo("up", 2, [rank, full], ut, 0), u);
            var jref = new Qwen4ExpTensorRef("inj", new GgufTensorInfo("inj", 2, [full, hc], jt, 0), j);
            for (int t = 0; t < tokens; t++)
                Qwen4ExpGatedResidual.MixStored(residual.AsSpan(t * full, full), norm,
                    d, dt, u, ut, j, jt,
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
            Assert.Equal(contiguous ? tokens + 2 : 0, ops.CombinedProjections);
            Match(expected, actual);
            Match(expectedInj, actualInj);
        }
    }
}
