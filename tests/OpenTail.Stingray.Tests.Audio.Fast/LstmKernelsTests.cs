using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public class LstmKernelsTests
{
    /// <summary>PyTorch's own formulas, one number at a time.</summary>
    private static float[] Plain(float[] x, float[] ih, float[] hh, float[] bih, float[] bhh, int steps, int inputs, int hidden, bool reverse)
    {
        double[] h = new double[hidden], c = new double[hidden], g = new double[4 * hidden];
        var output = new float[steps * hidden];
        for (int step = 0; step < steps; step++)
        {
            int t = reverse ? steps - 1 - step : step;
            for (int r = 0; r < g.Length; r++)
            {
                g[r] = bih[r] + bhh[r];
                for (int d = 0; d < inputs; d++) g[r] += ih[r * inputs + d] * x[t * inputs + d];
                for (int d = 0; d < hidden; d++) g[r] += hh[r * hidden + d] * h[d];
            }
            for (int j = 0; j < hidden; j++)
            {
                c[j] = Sigmoid(g[hidden + j]) * c[j] + Sigmoid(g[j]) * Math.Tanh(g[2 * hidden + j]);
                h[j] = Sigmoid(g[3 * hidden + j]) * Math.Tanh(c[j]);
                output[t * hidden + j] = (float)h[j];
            }
        }
        return output;
        static double Sigmoid(double v) => 1 / (1 + Math.Exp(-v));
    }

    private static float[] Random(Random rng, int length, float scale) => [.. Enumerable.Range(0, length).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale)];

    private static (float[] Ih, float[] Hh, float[] BiasIh, float[] BiasHh) Weights(Random rng, int inputs, int hidden) =>
        (Random(rng, 4 * hidden * inputs, 0.2f), Random(rng, 4 * hidden * hidden, 0.2f), Random(rng, 4 * hidden, 0.5f), Random(rng, 4 * hidden, 0.5f));

    private static void Same(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - actual[i]) < 2e-5f, $"{i}: {expected[i]} and {actual[i]}");
    }

    /// <summary>Below 32 hidden values there is no fast product, up to 256 it runs on one thread, above that on many.</summary>
    [Theory]
    [InlineData(1, 40, 24)]
    [InlineData(19, 40, 24)]
    [InlineData(37, 90, 64)]
    [InlineData(9, 64, 288)]
    public void ALayer_IsPyTorchs_InBothDirections(int steps, int inputs, int hidden)
    {
        var rng = new Random(7);
        float[] x = Random(rng, steps * inputs, 1f);
        var a = Weights(rng, inputs, hidden);
        var b = Weights(rng, inputs, hidden);
        float[] there = Plain(x, a.Ih, a.Hh, a.BiasIh, a.BiasHh, steps, inputs, hidden, reverse: false), back = Plain(x, b.Ih, b.Hh, b.BiasIh, b.BiasHh, steps, inputs, hidden, reverse: true);
        Same(there, LstmKernels.Layer(x, a.Ih, a.Hh, a.BiasIh, a.BiasHh, steps, inputs, hidden));
        Same(back, LstmKernels.Layer(x, b.Ih, b.Hh, b.BiasIh, b.BiasHh, steps, inputs, hidden, reverse: true));

        float[] both = LstmKernels.Bidirectional(x, a, b, steps, inputs, hidden);
        Same([.. Enumerable.Range(0, steps).SelectMany(t => there.Skip(t * hidden).Take(hidden).Concat(back.Skip(t * hidden).Take(hidden)))], both);
    }

    [Fact]
    public void WeightsOfAnotherSize_AreRefused() =>
        Assert.Throws<ArgumentException>(() => LstmKernels.Layer(new float[40], new float[10], new float[4 * 24 * 24], new float[96], new float[96], 1, 40, 24));
}
