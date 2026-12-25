using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Regression for the HC mix activation rounding. llama.cpp feeds Q8_0 matmuls a Q8 int8-grid activation
/// (d = amax/127 per 32-value block); the HC mix did not, which left a 1.08% error in hc_mixed-0 (Phase 0.2).
/// The rounding helper must match Stingray's own Q8_0 activation quantiser.
/// </summary>
public sealed class Qwen4ExpHcActivationTests
{
    [Fact]
    public unsafe void RoundToQ8Blocks_MatchesStingrayQ8_0Quantiser()
    {
        var rng = new Random(7);
        const int n = 256; // eight 32-value blocks
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);

        byte[] scratch = new byte[(n / 32) * 36];
        fixed (float* src = x)
        fixed (byte* dst = scratch)
        {
            SimdKernels.QuantizeRowToQ8_0(src, n, dst);
        }

        float[] rounded = (float[])x.Clone();
        Qwen4ExpGatedResidual.RoundToQ8Blocks(rounded);

        int mismatches = 0;
        for (int b = 0; b < n / 32; b++)
        {
            float d = BitConverter.ToSingle(scratch, b * 36);
            for (int i = 0; i < 32; i++)
            {
                sbyte q = (sbyte)scratch[b * 36 + 4 + i];
                float expected = d * q;
                if (MathF.Abs(expected - rounded[b * 32 + i]) > 1e-6f) mismatches++;
            }
        }
        Assert.True(mismatches <= 1, $"{mismatches} of {n} values differ from the Stingray Q8_0 quantiser.");
    }

    [Fact]
    public void RoundToQ8Blocks_IsIdempotent_AndKeepsZeroBlocks()
    {
        float[] x = new float[64];
        for (int i = 0; i < 32; i++) x[i] = i * 0.1f;
        Qwen4ExpGatedResidual.RoundToQ8Blocks(x);
        float[] once = (float[])x.Clone();
        Qwen4ExpGatedResidual.RoundToQ8Blocks(x);
        for (int i = 0; i < 64; i++) Assert.Equal(once[i], x[i], 6);
        for (int i = 32; i < 64; i++) Assert.Equal(0f, x[i]);
    }

    /// <summary>With inputs left in float the mix of a chunk is the mix with unpacked weights; with inputs in eight bits it only comes near.</summary>
    [Fact]
    public unsafe void MixStoredMulti_InFloat_IsTheMixWithUnpackedWeights()
    {
        const int tokens = 27, hc = 4, embed = 64, low = 32, wide = hc * embed;
        var rng = new Random(5);
        float[] Values(int count, float reach) => [.. Enumerable.Range(0, count).Select(_ => (rng.NextSingle() * 2 - 1) * reach)];
        // A Q8_0 block is a half-precision scale and 32 signed bytes.
        (byte[] Stored, float[] Plain) Weights(int rows, int cols)
        {
            var stored = new byte[rows * cols / 32 * 34];
            var plain = new float[rows * cols];
            for (int b = 0; b < plain.Length / 32; b++)
            {
                var scale = (Half)(0.001f + 0.002f * rng.NextSingle());
                BitConverter.TryWriteBytes(stored.AsSpan(b * 34), scale);
                for (int i = 0; i < 32; i++)
                {
                    sbyte q = (sbyte)rng.Next(-127, 128);
                    stored[b * 34 + 2 + i] = (byte)q;
                    plain[b * 32 + i] = (float)scale * q;
                }
            }
            return (stored, plain);
        }
        var (down, downPlain) = Weights(low, wide);
        var (up, upPlain) = Weights(wide, low);
        var (inject, injectPlain) = Weights(hc, wide);
        float[] x = Values(tokens * wide, 3f), norm = Values(wide, 1.5f);

        (float[] Mixed, float[] Inject) Mix(bool inFloat)
        {
            float[] mixed = new float[tokens * embed], injected = new float[tokens * hc];
            fixed (byte* d = down, u = up, i = inject)
                Qwen4ExpGatedResidual.MixStoredMulti(x, norm, d, DType.Q8_0, u, DType.Q8_0, i, DType.Q8_0, mixed, injected, tokens, hc, embed, low, 1e-6f,
                    new float[tokens * wide], new float[tokens * (low + hc)], new float[tokens * wide], new float[tokens * wide], inFloat);
            return (mixed, injected);
        }

        var expected = (Mixed: new float[tokens * embed], Inject: new float[tokens * hc]);
        for (int t = 0; t < tokens; t++)
        {
            var normed = new float[wide];
            for (int c = 0; c < hc; c++)
            {
                double square = 0;
                for (int i = 0; i < embed; i++) square += (double)x[t * wide + c * embed + i] * x[t * wide + c * embed + i];
                double size = Math.Sqrt(square / embed + 1e-6);
                for (int i = 0; i < embed; i++) normed[c * embed + i] = (float)(x[t * wide + c * embed + i] / size) * norm[c * embed + i];
            }
            double[] Times(float[] matrix, int rows, Func<int, double> input, int cols) =>
                [.. Enumerable.Range(0, rows).Select(r => Enumerable.Range(0, cols).Sum(k => matrix[r * cols + k] * input(k)))];
            double[] lo = [.. Times(downPlain, low, k => normed[k], wide).Select(v => v / hc / (1 + Math.Exp(-v / hc)))];
            var gate = Times(upPlain, wide, k => lo[k], low);
            for (int i = 0; i < embed; i++)
                expected.Mixed[t * embed + i] = (float)Enumerable.Range(0, hc).Sum(c => normed[c * embed + i] / (1 + Math.Exp(-gate[c * embed + i])) / hc);
            Times(injectPlain, hc, k => normed[k], wide).Select(v => (float)v).ToArray().CopyTo(expected.Inject, t * hc);
        }

        static double Distance(float[] a, float[] b) => Math.Sqrt(a.Zip(b, (p, q) => (double)(p - q) * (p - q)).Sum() / b.Sum(v => (double)v * v));
        var (inFloat, inBytes) = (Mix(true), Mix(false));
        Assert.InRange(Distance(inFloat.Mixed, expected.Mixed), 0, 1e-5);
        Assert.InRange(Distance(inFloat.Inject, expected.Inject), 0, 1e-5);
        Assert.InRange(Distance(inBytes.Mixed, expected.Mixed), 1e-5, 2e-2);
        Assert.InRange(Distance(inBytes.Inject, expected.Inject), 1e-5, 2e-2);
    }
}
