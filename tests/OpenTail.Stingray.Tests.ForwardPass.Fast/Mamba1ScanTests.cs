using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The Mamba-1 selective scan (per-channel, per-state decay, llama.cpp <c>ggml_ssm_scan</c> element-wise branch) against a naive
/// double-precision reference of the same equations, over several shapes and token counts. A is negative (as in Mamba) and dt varies
/// per channel, so a scalar decay or a missing softplus fails these tests.
/// </summary>
public sealed class Mamba1ScanTests
{
    [Theory]
    [InlineData(1, 3, 4, 41)]
    [InlineData(6, 5, 8, 42)]
    [InlineData(9, 4, 16, 43)]
    public void SelectiveScan_MatchesNaiveReference(int tokens, int dInner, int dState, int seed)
    {
        var rnd = new Random(seed);
        float[] x = Rand(rnd, tokens * dInner, -1f, 1f);
        float[] dt = Rand(rnd, tokens * dInner, -2f, 2f);
        float[] a = Rand(rnd, dInner * dState, -2f, -0.05f);   // negative decay rates, Mamba-style
        float[] b = Rand(rnd, tokens * dState, -1f, 1f);
        float[] c = Rand(rnd, tokens * dState, -1f, 1f);
        float[] state = Rand(rnd, dInner * dState, -0.5f, 0.5f);
        float[] y = new float[tokens * dInner];

        double[,] s = new double[dInner, dState];
        for (int i = 0; i < dInner; i++)
            for (int k = 0; k < dState; k++) s[i, k] = state[i * dState + k];
        double[] yRef = new double[tokens * dInner];
        for (int t = 0; t < tokens; t++)
            for (int i = 0; i < dInner; i++)
            {
                double dtp = Math.Log(1.0 + Math.Exp(dt[t * dInner + i]));
                double acc = 0;
                for (int k = 0; k < dState; k++)
                {
                    double dA = Math.Exp(dtp * a[i * dState + k]);
                    s[i, k] = dA * s[i, k] + x[t * dInner + i] * dtp * b[t * dState + k];
                    acc += s[i, k] * c[t * dState + k];
                }
                yRef[t * dInner + i] = acc;
            }

        Mamba1Kernels.SelectiveScan(x, dt, a, b, c, state, y, tokens, dInner, dState);

        for (int i = 0; i < y.Length; i++)
            Assert.True(Math.Abs(y[i] - yRef[i]) <= 1e-4 * Math.Abs(yRef[i]) + 1e-5, $"y[{i}]: {y[i]} vs {yRef[i]}");
        for (int i = 0; i < dInner; i++)
            for (int k = 0; k < dState; k++)
                Assert.True(Math.Abs(state[i * dState + k] - s[i, k]) <= 1e-4 * Math.Abs(s[i, k]) + 1e-5,
                    $"state[{i},{k}]: {state[i * dState + k]} vs {s[i, k]}");
    }

    [Fact]
    public void Softplus_MatchesDefinitionAndPassesLargeValues()
    {
        Assert.Equal(MathF.Log(1f + MathF.Exp(0.5f)), Mamba1Kernels.Softplus(0.5f), 5);
        Assert.Equal(30f, Mamba1Kernels.Softplus(30f));
    }

    private static float[] Rand(Random rnd, int n, float lo, float hi)
    {
        var arr = new float[n];
        for (int i = 0; i < n; i++) arr[i] = lo + (hi - lo) * (float)rnd.NextDouble();
        return arr;
    }
}
