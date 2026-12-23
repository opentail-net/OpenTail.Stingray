using System.Numerics;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// The Snake activation of the neural vocoders, <c>x + scale * sin(alpha * x)^2</c>.
/// The square repeats every pi and loses the sign, so one reduction to [-pi/2, pi/2] and one polynomial are enough: no quadrant, no table.
/// </summary>
public static class SnakeKernels
{
    /// <summary>One alpha and one scale for the whole row. <paramref name="y"/> may be <paramref name="x"/>.</summary>
    public static void Run(ReadOnlySpan<float> x, Span<float> y, float alpha, float scale)
    {
        Vector<float> a = new(alpha), s = new(scale);
        int i = 0;
        for (; i <= x.Length - Vector<float>.Count; i += Vector<float>.Count) Snake(new Vector<float>(x[i..]), a, s).CopyTo(y[i..]);
        if (i < x.Length) Tail(x[i..], y[i..], a, s);
    }

    /// <summary>Each value has its own alpha and scale: rows of channels instead of rows of time.</summary>
    public static void Run(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> alpha, ReadOnlySpan<float> scale)
    {
        int i = 0;
        for (; i <= x.Length - Vector<float>.Count; i += Vector<float>.Count)
            Snake(new Vector<float>(x[i..]), new Vector<float>(alpha[i..]), new Vector<float>(scale[i..])).CopyTo(y[i..]);
        if (i < x.Length) Tail(x[i..], y[i..], Load(alpha[i..x.Length]), Load(scale[i..x.Length]));
    }

    /// <summary>[channels, t] with one alpha per channel and <c>scale = 1 / alpha</c> (nothing is added where alpha is 0), on all threads.</summary>
    public static void Channels(float[] x, float[] y, float[] alpha, int channels, int t) => Parallel.For(0, channels, c =>
    {
        float a = alpha[c];
        Run(x.AsSpan(c * t, t), y.AsSpan(c * t, t), a, MathF.Abs(a) > 1e-9f ? 1f / a : 0f);
    });

    private static void Tail(ReadOnlySpan<float> x, Span<float> y, Vector<float> alpha, Vector<float> scale)
    {
        var last = Snake(Load(x), alpha, scale);
        MemoryMarshal.CreateReadOnlySpan(ref System.Runtime.CompilerServices.Unsafe.As<Vector<float>, float>(ref last), x.Length).CopyTo(y);
    }

    private static Vector<float> Load(ReadOnlySpan<float> part)
    {
        Span<float> full = stackalloc float[Vector<float>.Count];
        full.Clear();
        part.CopyTo(full);
        return new Vector<float>(full);
    }

    private static Vector<float> Snake(Vector<float> x, Vector<float> alpha, Vector<float> scale)
    {
        var u = x * alpha;
        var turns = Vector.Round(u * (1f / MathF.PI));
        // pi in two parts, so that the reduction stays exact for many turns.
        var r = Vector.FusedMultiplyAdd(turns, new Vector<float>(-3.14159274f), u);
        r = Vector.FusedMultiplyAdd(turns, new Vector<float>(8.74227766e-8f), r);
        var r2 = r * r;
        // Minimax sine of degree 11 on [-pi/2, pi/2].
        var p = Vector.FusedMultiplyAdd(r2, new Vector<float>(-2.3889859e-8f), new Vector<float>(2.7525562e-6f));
        p = Vector.FusedMultiplyAdd(p, r2, new Vector<float>(-1.9840874e-4f));
        p = Vector.FusedMultiplyAdd(p, r2, new Vector<float>(8.3333310e-3f));
        p = Vector.FusedMultiplyAdd(p, r2, new Vector<float>(-0.16666667f));
        var sin = Vector.FusedMultiplyAdd(p * r2, r, r);
        return Vector.FusedMultiplyAdd(sin * sin, scale, x);
    }
}
