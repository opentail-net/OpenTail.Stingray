using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>The shared activation functions against their definitions in double precision. Private copies in three speech models were up to 2.4% off (2026-12-25).</summary>
public unsafe class ActivationKernelsTests
{
    private static double Tanh(double x) => 0.5 * x * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
    private static double Silu(double x) => x / (1 + Math.Exp(-x));
    private static double Mish(double x) => x * Math.Tanh(Math.Log(1 + Math.Exp(x)));

    /// <summary>x times the normal distribution's area up to x, from Simpson's rule over the density.</summary>
    private static double Exact(double x)
    {
        const int steps = 400;
        double h = x / steps, sum = 0;
        for (int i = 0; i <= steps; i++) sum += (i is 0 or steps ? 1 : i % 2 == 1 ? 4 : 2) * Math.Exp(-0.5 * i * h * i * h);
        return x * (0.5 + sum * h / 3 / Math.Sqrt(2 * Math.PI));
    }

    private static void Check(Func<float[], float[]> kernel, Func<double, double> truth, double most)
    {
        var x = new float[4003];
        for (int i = 0; i < x.Length; i++) x[i] = -10f + 20f * i / (x.Length - 1);
        var y = kernel([.. x]);
        for (int i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(y[i] - truth(x[i])) <= most, $"at {x[i]}: {y[i]} instead of {truth(x[i])}");

        // Far out it is x or nothing, never NaN.
        Assert.Equal([0f, 300f], kernel([-300f, 300f]).Select(v => MathF.Abs(v) < 1e-6f ? 0f : v));
        Assert.Equal([0f, 300f, 0f, 300f, 0f, 300f, 0f, 300f], kernel([-300f, 300f, -300f, 300f, -300f, 300f, -300f, 300f]).Select(v => MathF.Abs(v) < 1e-6f ? 0f : v));

        // Many values on many threads are the same bits as a few at a time.
        var rnd = new Random(1);
        var many = new float[200_003];
        for (int i = 0; i < many.Length; i++) many[i] = rnd.NextSingle() * 12f - 6f;
        var expected = many.Chunk(8).SelectMany(kernel).ToArray();
        Assert.Equal(expected, kernel([.. many]));
    }

    [Fact]
    public void GeluTanh_MatchesItsDefinition() => Check(x => { SimdKernels.GeluInPlace(x); return x; }, Tanh, 2e-6);

    [Fact]
    public void GeluExact_MatchesItsDefinition() => Check(x => { ErfGelu.InPlace(x); return x; }, Exact, 2e-6);

    [Fact]
    public void Silu_MatchesItsDefinition() => Check(x => { SimdKernels.SiluInPlace(x); return x; }, Silu, 2e-6);

    [Fact]
    public void Mish_MatchesItsDefinition() => Check(x => { SimdKernels.MishInPlace(x); return x; }, Mish, 2e-6);
}
