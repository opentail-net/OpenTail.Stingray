using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The four cached RoPE rotations in <see cref="SimdKernels"/> that no default-run test called before: <c>ApplyRoPECached</c> (consecutive
/// pairs 2i, 2i+1), <c>ApplyRoPECachedNeox</c> (pairs i, i+headDim/2), and their partial forms, which rotate only the first ropeDim dims and
/// leave [ropeDim, headDim) untouched. Each kernel takes a per-position table of cos and sin for pair i. The reference uses the same float
/// table and differs only in the pairing and the rotation arithmetic, which is what these tests pin. The table is built here with the usual
/// angle = pos * theta^(-2i/ropeDim); that construction is not under test.
/// </summary>
public sealed unsafe class RopeCachedReferenceTests
{
    private const int Heads = 3;
    private const int Position = 5;
    private const double Theta = 10000.0;
    private const double Tolerance = 1e-5;

    [Theory]
    [InlineData(64)]  // AVX path, 16 pairs of 4 per iteration, no tail
    [InlineData(36)]  // AVX loop over 16 pairs, then a scalar tail of 2
    public void ApplyRoPECached_RotatesConsecutivePairs(int headDim)
    {
        float[] x = MakeInput(Heads * headDim, 71 + headDim);
        var (cos, sin) = MakeTable(headDim);
        float[] expected = Reference(x, cos, sin, Heads, headDim, headDim, neox: false);

        float[] got = (float[])x.Clone();
        fixed (float* p = got)
        fixed (float* c = cos)
        fixed (float* s = sin)
            SimdKernels.ApplyRoPECached(p, c, s, Heads, headDim);

        AssertClose(expected, got, nameof(SimdKernels.ApplyRoPECached));
    }

    [Theory]
    [InlineData(64)]  // AVX path, two 8-pair chunks, no tail
    [InlineData(36)]  // two 8-pair AVX chunks, then a scalar tail of 2
    public void ApplyRoPECachedNeox_RotatesHalfSplitPairs(int headDim)
    {
        float[] x = MakeInput(Heads * headDim, 81 + headDim);
        var (cos, sin) = MakeTable(headDim);
        float[] expected = Reference(x, cos, sin, Heads, headDim, headDim, neox: true);

        float[] got = (float[])x.Clone();
        fixed (float* p = got)
        fixed (float* c = cos)
        fixed (float* s = sin)
            SimdKernels.ApplyRoPECachedNeox(p, c, s, Heads, headDim);

        AssertClose(expected, got, nameof(SimdKernels.ApplyRoPECachedNeox));
    }

    [Theory]
    [InlineData(128, 64)]  // GLM4-shaped: rotate 64 of 128 dims, interleaved
    [InlineData(40, 16)]
    public void ApplyRoPECachedPartial_RotatesOnlyTheRopeDims(int headDim, int ropeDim)
    {
        float[] x = MakeInput(Heads * headDim, 91 + headDim);
        var (cos, sin) = MakeTable(ropeDim);
        float[] expected = Reference(x, cos, sin, Heads, headDim, ropeDim, neox: false);

        float[] got = (float[])x.Clone();
        fixed (float* p = got)
        fixed (float* c = cos)
        fixed (float* s = sin)
            SimdKernels.ApplyRoPECachedPartial(p, c, s, Heads, headDim, ropeDim);

        AssertClose(expected, got, nameof(SimdKernels.ApplyRoPECachedPartial));
        AssertPassThrough(x, got, Heads, headDim, ropeDim, nameof(SimdKernels.ApplyRoPECachedPartial));
    }

    [Theory]
    [InlineData(256, 64)]  // qwen35moe-shaped: rotate 64 of 256 dims, NEOX
    [InlineData(40, 16)]
    public void ApplyRoPECachedNeoxPartial_RotatesHalfSplitRopeDims(int headDim, int ropeDim)
    {
        float[] x = MakeInput(Heads * headDim, 101 + headDim);
        var (cos, sin) = MakeTable(ropeDim);
        float[] expected = Reference(x, cos, sin, Heads, headDim, ropeDim, neox: true);

        float[] got = (float[])x.Clone();
        fixed (float* p = got)
        fixed (float* c = cos)
        fixed (float* s = sin)
            SimdKernels.ApplyRoPECachedNeoxPartial(p, c, s, Heads, headDim, ropeDim);

        AssertClose(expected, got, nameof(SimdKernels.ApplyRoPECachedNeoxPartial));
        AssertPassThrough(x, got, Heads, headDim, ropeDim, nameof(SimdKernels.ApplyRoPECachedNeoxPartial));
    }

    /// <summary>Rotates pair i of each head by (cos[i], sin[i]). neox pairs (i, i+half); otherwise (2i, 2i+1). Only the first ropeDim dims are rotated.</summary>
    private static float[] Reference(float[] x, float[] cos, float[] sin, int heads, int headDim, int ropeDim, bool neox)
    {
        float[] y = (float[])x.Clone();
        int half = ropeDim / 2;
        for (int h = 0; h < heads; h++)
        {
            int b = h * headDim;
            for (int i = 0; i < half; i++)
            {
                int i0 = b + (neox ? i : 2 * i);
                int i1 = b + (neox ? i + half : 2 * i + 1);
                double x0 = x[i0], x1 = x[i1], c = cos[i], s = sin[i];
                y[i0] = (float)(x0 * c - x1 * s);
                y[i1] = (float)(x0 * s + x1 * c);
            }
        }
        return y;
    }

    private static (float[] Cos, float[] Sin) MakeTable(int ropeDim)
    {
        int half = ropeDim / 2;
        var cos = new float[half];
        var sin = new float[half];
        for (int i = 0; i < half; i++)
        {
            double angle = Position * Math.Pow(Theta, -2.0 * i / ropeDim);
            cos[i] = (float)Math.Cos(angle);
            sin[i] = (float)Math.Sin(angle);
        }
        return (cos, sin);
    }

    private static void AssertClose(float[] expected, float[] got, string kernel)
    {
        Assert.Equal(expected.Length, got.Length);
        double worst = 0;
        int at = 0;
        for (int k = 0; k < expected.Length; k++)
        {
            double d = Math.Abs(expected[k] - got[k]);
            if (d > worst) { worst = d; at = k; }
        }
        Assert.True(worst <= Tolerance,
            $"{kernel}: element {at} expected {expected[at]:G9} got {got[at]:G9} (max abs diff {worst:G3})");
    }

    private static void AssertPassThrough(float[] input, float[] got, int heads, int headDim, int ropeDim, string kernel)
    {
        for (int h = 0; h < heads; h++)
            for (int k = h * headDim + ropeDim; k < (h + 1) * headDim; k++)
                Assert.True(input[k] == got[k],
                    $"{kernel}: unrotated dim {k} changed from {input[k]:G9} to {got[k]:G9}");
    }

    private static float[] MakeInput(int count, int seed)
    {
        var rng = new Random(seed);
        float[] x = new float[count];
        for (int i = 0; i < count; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }
}
