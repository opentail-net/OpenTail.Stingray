namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// The YaRN rope row used by the scaled-RoPE paths (<c>SimdKernels.BuildYarnRopeRow</c>) against the YaRN definition as ggml
/// implements it: <c>ggml_rope_yarn_corr_dims</c> (ggml.c), <c>rope_yarn_ramp</c> and <c>rope_yarn</c> (ggml-cpu/ops.cpp), which cite
/// jquesnelle/yarn. The expected values are a double-precision evaluation of that definition written here, not the code under test.
/// No checkpoint is involved: this pins the correction bounds, the ramp (indexed by the pair index), the ramp mix and the magnitude scale.
/// Positions are kept small (0, 1, 37) so float accumulation of the angle stays far inside the tolerance.
/// </summary>
public sealed unsafe class SimdYarnRopeTests
{
    private const int HeadDim = 8;
    private const float Theta = 10000f;
    private const int OrigCtx = 4096;
    private const float Factor = 16f;

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(37)]
    public void YarnRow_MatchesTheGgmlDefinition_AtFactor16(int position)
    {
        AssertRow(position, freqScale: 1f / Factor, extFactor: 1f, attnFactor: 1f);
    }

    [Fact]
    public void YarnRow_WithAnAttnFactor_ScalesTheYarnMagnitude()
    {
        AssertRow(37, freqScale: 1f / Factor, extFactor: 1f, attnFactor: 0.8f);
    }

    [Fact]
    public void PlainRow_IsUnscaledRope_AndTheYarnRowDiffersFromIt()
    {
        AssertRow(37, freqScale: 1f, extFactor: 0f, attnFactor: 1f);

        // The YaRN case must really differ from plain rope, or the assertions above would prove nothing.
        double[] yarn = Row(37, 1f / Factor, 1f, 1f);
        double[] plain = Row(37, 1f, 0f, 1f);
        double largest = 0;
        for (int i = 0; i < yarn.Length; i++) largest = Math.Max(largest, Math.Abs(yarn[i] - plain[i]));
        Assert.True(largest > 0.05, $"YaRN and plain rows differ by only {largest:F6}");
    }

    private static void AssertRow(int position, float freqScale, float extFactor, float attnFactor)
    {
        double[] got = Row(position, freqScale, extFactor, attnFactor);
        double[] want = Reference(position, freqScale, extFactor, attnFactor);
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.Equal(want[i], got[i], 4); // |diff| below 5e-5
    }

    /// <summary>cos values followed by sin values, for pairs 0 .. headDim/2 - 1.</summary>
    private static double[] Row(int position, float freqScale, float extFactor, float attnFactor)
    {
        int half = HeadDim / 2;
        float[] cos = new float[half];
        float[] sin = new float[half];
        fixed (float* c = cos, s = sin)
            OpenTail.Stingray.Cpu.SimdKernels.BuildYarnRopeRow(c, s, position, HeadDim, Theta, OrigCtx, freqScale, extFactor, attnFactor);
        return cos.Concat(sin).Select(v => (double)v).ToArray();
    }

    /// <summary>The YaRN definition (ggml rope_yarn, rope_yarn_ramp, ggml_rope_yarn_corr_dims) in double precision.</summary>
    private static double[] Reference(int position, float freqScale, float extFactor, float attnFactor)
    {
        int half = HeadDim / 2;

        // ggml_rope_yarn_corr_dim: n_dims * log(n_ctx_orig / (n_rot * 2 * pi)) / (2 * log(base)).
        double Corr(double nRot) => HeadDim * Math.Log(OrigCtx / (nRot * 2 * Math.PI)) / (2 * Math.Log(Theta));
        // ggml_rope_yarn_corr_dims: start = floor(corr(beta_fast)), end = ceil(corr(beta_slow)), clamped to [0, n_dims - 1].
        double low = Math.Max(0, Math.Floor(Corr(32)));
        double high = Math.Min(HeadDim - 1, Math.Ceiling(Corr(1)));

        double[] cos = new double[half];
        double[] sin = new double[half];
        for (int i = 0; i < half; i++)
        {
            double extrap = position * Math.Pow(Theta, -2.0 * i / HeadDim);
            double interp = freqScale * extrap;
            // rope_yarn_ramp(low, high, i0) with i0 = 2i, so i0 / 2 = i (the pair index).
            double ramp = 1 - Math.Min(1, Math.Max(0, (i - low) / Math.Max(0.001, high - low)));
            double mix = ramp * extFactor;
            double theta = interp * (1 - mix) + extrap * mix;
            double mscale = attnFactor;
            if (extFactor != 0) mscale *= 1 + 0.1 * Math.Log(1.0 / freqScale);
            cos[i] = Math.Cos(theta) * mscale;
            sin[i] = Math.Sin(theta) * mscale;
        }
        return cos.Concat(sin).ToArray();
    }
}
