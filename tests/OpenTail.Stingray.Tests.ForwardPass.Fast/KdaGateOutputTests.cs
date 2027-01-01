using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The KDA decay gate and the KDA output path (bailingmoe3.cpp) against their closed-form definitions.
/// </summary>
public sealed class KdaGateOutputTests
{
    [Theory]
    [InlineData(1, 1, 4, 11)]
    [InlineData(4, 3, 8, 12)]
    [InlineData(3, 2, 43, 13)]
    public void ComputeGate_MatchesClosedForm_AndStaysInDecayRange(int tokens, int heads, int d, int seed)
    {
        var rnd = new Random(seed);
        int width = heads * d;
        float lb = -3f;
        float[] pre = Rand(rnd, tokens * width, -2f, 2f);
        float[] bias = Rand(rnd, width, -1f, 1f);
        float[] a = Rand(rnd, heads, 0.5f, 2f);
        float[] g = new float[tokens * width];

        KdaKernels.ComputeGate(pre, bias, a, lb, g, tokens, heads, d);

        for (int t = 0; t < tokens; t++)
            for (int h = 0; h < heads; h++)
                for (int c = 0; c < d; c++)
                {
                    int idx = t * width + h * d + c;
                    double x = a[h] * (pre[idx] + bias[h * d + c]);
                    double expected = lb / (1.0 + Math.Exp(-x));
                    Assert.True(Math.Abs(g[idx] - expected) <= 1e-5 + 1e-5 * Math.Abs(expected),
                        $"gate t={t} h={h} c={c}: {g[idx]} vs {expected}");
                    Assert.True(g[idx] <= 0f && g[idx] >= lb);
                    Assert.True(Math.Exp(g[idx]) > 0.0 && Math.Exp(g[idx]) <= 1.0 + 1e-6);
                }
    }

    [Theory]
    [InlineData(1, 1, 4, 21)]
    [InlineData(3, 2, 8, 22)]
    [InlineData(3, 2, 43, 23)]
    public void OutputGate_MatchesRmsNormTimesSigmoid(int tokens, int heads, int d, int seed)
    {
        var rnd = new Random(seed);
        int width = heads * d;
        float eps = 1e-6f;
        float[] output = Rand(rnd, tokens * width, -2f, 2f);
        float[] gatePre = Rand(rnd, tokens * width, -3f, 3f);
        float[] w = Rand(rnd, d, 0.5f, 1.5f);
        float[] expected = new float[tokens * width];

        for (int t = 0; t < tokens; t++)
            for (int h = 0; h < heads; h++)
            {
                int b0 = t * width + h * d;
                double ss = 0;
                for (int c = 0; c < d; c++) ss += (double)output[b0 + c] * output[b0 + c];
                double inv = 1.0 / Math.Sqrt(ss / d + eps);
                for (int c = 0; c < d; c++)
                {
                    double normed = output[b0 + c] * inv * w[c];
                    double sig = 1.0 / (1.0 + Math.Exp(-gatePre[b0 + c]));
                    expected[b0 + c] = (float)(normed * sig);
                }
            }

        KdaKernels.OutputGate(output, gatePre, w, eps, tokens, heads, d);

        for (int i = 0; i < output.Length; i++)
            Assert.True(Math.Abs(output[i] - expected[i]) <= 1e-4 * Math.Abs(expected[i]) + 1e-5, $"output[{i}]: {output[i]} vs {expected[i]}");
    }

    [Theory]
    [InlineData(2, 8, 31)]
    [InlineData(16, 128, 32)]
    public void L2NormPerHead_MatchesSqrtSumPlusEps(int heads, int d, int seed)
    {
        var rnd = new Random(seed);
        float eps = 1e-6f;
        float[] x = Rand(rnd, heads * d, -2f, 2f);
        double[] expected = new double[x.Length];
        for (int h = 0; h < heads; h++)
        {
            double ss = 0;
            for (int i = 0; i < d; i++) ss += (double)x[h * d + i] * x[h * d + i];
            for (int i = 0; i < d; i++) expected[h * d + i] = x[h * d + i] / Math.Sqrt(ss + eps);
        }
        KdaKernels.L2NormPerHead(x, heads, d, eps);
        for (int i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(x[i] - expected[i]) <= 1e-5 + 1e-5 * Math.Abs(expected[i]), $"l2[{i}]: {x[i]} vs {expected[i]}");
    }

    [Fact]
    public void L2NormPerHead_IsNearZeroSafe_WhereMaxFormDiffers()
    {
        // A tiny vector: x / sqrt(sum + eps) keeps the sign and shrinks it toward 0; the max(norm, eps) form would
        // rescale it to unit eps-normalised magnitude. This pins the llama.cpp form.
        float[] x = { 1e-4f, 0f, 0f, 0f };
        KdaKernels.L2NormPerHead(x, 1, 4, 1e-6f);
        double expected = 1e-4 / Math.Sqrt(1e-8 + 1e-6);
        Assert.True(Math.Abs(x[0] - expected) <= 1e-6 * Math.Abs(expected) + 1e-9, $"got {x[0]}, expected {expected}");
    }

    private static float[] Rand(Random rnd, int n, float lo, float hi)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = lo + (hi - lo) * (float)rnd.NextDouble();
        return a;
    }
}
