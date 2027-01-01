using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The KDA recurrence (llama.cpp ggml gated-delta-net, <c>kda</c> branch, 36d818e16) against a naive double-precision reference of the
/// same four equations. The gate varies per channel (per-channel decay), so a scalar-decay implementation fails these tests.
/// </summary>
public sealed class KdaRecurrenceTests
{
    [Theory]
    [InlineData(1, 1, 4, 1)]
    [InlineData(5, 3, 8, 2)]
    [InlineData(7, 2, 16, 3)]
    [InlineData(6, 2, 40, 4)]    // 32 values at a time, and the eight left over
    [InlineData(5, 3, 128, 5)]   // Ling-3.0-tiny's head width
    public void MatchesNaiveReference(int tokens, int heads, int d, int seed)
    {
        var rnd = new Random(seed);
        int n = tokens * heads * d;
        float[] q = Rand(rnd, n, -1f, 1f);
        float[] k = Rand(rnd, n, -1f, 1f);
        float[] v = Rand(rnd, n, -1f, 1f);
        float[] g = Rand(rnd, n, -2f, 0f);           // log-decay, <= 0 as in the KDA gate
        float[] beta = Rand(rnd, tokens * heads, 0.05f, 0.95f);
        float[] state = Rand(rnd, heads * d * d, -0.5f, 0.5f);
        float[] output = new float[n];

        // Reference: S[h][i][j] with M[j * d + i] = S[i][j] (the kernel's layout), in double precision.
        double[,,] s = new double[heads, d, d];
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                    s[h, i, j] = state[h * d * d + j * d + i];
        double scale = 1.0 / Math.Sqrt(d);
        double[] expRef = new double[d];
        double[,] outRef = new double[tokens * heads, d];
        for (int t = 0; t < tokens; t++)
            for (int h = 0; h < heads; h++)
            {
                int tb = t * heads + h;
                double b = beta[tb];
                for (int i = 0; i < d; i++)
                {
                    expRef[i] = Math.Exp(g[tb * d + i]);
                    for (int j = 0; j < d; j++) s[h, i, j] *= expRef[i];
                }
                double[] delta = new double[d];
                for (int j = 0; j < d; j++)
                {
                    double sum = 0;
                    for (int i = 0; i < d; i++) sum += s[h, i, j] * k[tb * d + i];
                    delta[j] = (v[tb * d + j] - sum) * b;
                }
                for (int i = 0; i < d; i++)
                    for (int j = 0; j < d; j++)
                        s[h, i, j] += k[tb * d + i] * delta[j];
                for (int j = 0; j < d; j++)
                {
                    double sum = 0;
                    for (int i = 0; i < d; i++) sum += s[h, i, j] * q[tb * d + i];
                    outRef[tb, j] = sum * scale;
                }
            }

        KdaKernels.Recurrence(q, k, v, g, beta, state, output, tokens, heads, d);

        for (int t = 0; t < tokens; t++)
            for (int h = 0; h < heads; h++)
                for (int j = 0; j < d; j++)
                {
                    int tb = t * heads + h;
                    double expected = outRef[tb, j];
                    Assert.True(Math.Abs(output[tb * d + j] - expected) <= 1e-4 * Math.Abs(expected) + 1e-5,
                        $"output t={t} h={h} j={j}: kernel {output[tb * d + j]} vs reference {expected}");
                }
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                {
                    double expected = s[h, i, j];
                    float actual = state[h * d * d + j * d + i];
                    Assert.True(Math.Abs(actual - expected) <= 1e-4 * Math.Abs(expected) + 1e-5,
                        $"state h={h} S[{i},{j}]: kernel {actual} vs reference {expected}");
                }
    }

    [Fact]
    public void RejectsShortBuffers()
    {
        float[] small = new float[3];
        float[] ok = new float[16];
        Assert.Throws<ArgumentException>(() =>
            KdaKernels.Recurrence(small, ok, ok, ok, new float[1], new float[16], new float[16], 1, 1, 4));
    }

    private static float[] Rand(Random rnd, int n, float lo, float hi)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = lo + (hi - lo) * (float)rnd.NextDouble();
        return a;
    }
}
