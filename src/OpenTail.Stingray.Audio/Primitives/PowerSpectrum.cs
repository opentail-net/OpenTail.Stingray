using System.Collections.Concurrent;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// The power of each frequency in a frame of real samples, in n log n steps, for even sizes made of 2, 3 and 5 (400, 512, 1024, 1920...). Two samples count as one complex number, so the transform has half
/// the size; it is Stockham's, whose stages write their results in order instead of sorting at the end.
/// </summary>
internal sealed class PowerSpectrum
{
    private static readonly ConcurrentDictionary<int, PowerSpectrum?> Sizes = new();

    [ThreadStatic] private static float[]? t_room;

    private readonly int _half;
    private readonly (int Radix, int Parts, float[] Cos, float[] Sin)[] _stages;
    private readonly float[] _cos, _sin;

    /// <summary>For frames of <paramref name="size"/> samples, or null where the size has other factors.</summary>
    public static PowerSpectrum? Of(int size) => Sizes.GetOrAdd(size, static n =>
    {
        if (n < 4 || n % 2 != 0) return null;
        int rest = n / 2;
        var radices = new List<int>();
        foreach (int radix in (ReadOnlySpan<int>)[4, 2, 3, 5])
            for (; rest % radix == 0; rest /= radix) radices.Add(radix);
        return rest == 1 ? new(n, radices) : null;
    });

    private PowerSpectrum(int size, List<int> radices)
    {
        _half = size / 2;
        _stages = new (int, int, float[], float[])[radices.Count];
        for (int stage = 0, n = _half; stage < _stages.Length; n /= radices[stage++])
        {
            // Output j of part p adds up its inputs k, each turned by j * (p + k * parts) steps of n.
            int radix = radices[stage], parts = n / radix;
            float[] cos = new float[n * radix], sin = new float[cos.Length];
            for (int p = 0, at = 0; p < parts; p++)
                for (int j = 0; j < radix; j++)
                    for (int k = 0; k < radix; k++, at++) (sin[at], cos[at]) = Turn((long)j * (p + k * parts) % n, n);
            _stages[stage] = (radix, parts, cos, sin);
        }
        (_cos, _sin) = (new float[_half + 1], new float[_half + 1]);
        for (int k = 0; k <= _half; k++) (_sin[k], _cos[k]) = Turn(k, size);

        static (float Sin, float Cos) Turn(long step, int of)
        {
            var (sin, cos) = Math.SinCos(-2 * Math.PI * step / of);
            return ((float)sin, (float)cos);
        }
    }

    /// <param name="samples">A whole frame, its window already in it.</param>
    /// <param name="power">|X[k]|^2 for k from 0 to half the size.</param>
    public void Of(ReadOnlySpan<float> samples, Span<float> power)
    {
        int n = _half;
        float[] room = t_room is { } had && had.Length >= 4 * n ? had : t_room = new float[4 * n];
        Span<float> re = room.AsSpan(0, n), im = room.AsSpan(n, n), toRe = room.AsSpan(2 * n, n), toIm = room.AsSpan(3 * n, n);
        for (int i = 0; i < n; i++) (re[i], im[i]) = (samples[2 * i], samples[2 * i + 1]);
        int together = 1; // values that every step of a stage treats alike
        foreach (var (radix, parts, cos, sin) in _stages)
        {
            Step(re, im, toRe, toIm, radix, parts, together, cos, sin);
            together *= radix;
            Span<float> lastRe = re, lastIm = im;
            re = toRe;
            im = toIm;
            toRe = lastRe;
            toIm = lastIm;
        }
        for (int k = 0; k <= n; k++)
        {
            // The even samples' transform plus the odd samples' one, turned.
            int a = k == n ? 0 : k, b = k == 0 ? 0 : n - k;
            float evenRe = 0.5f * (re[a] + re[b]), evenIm = 0.5f * (im[a] - im[b]), oddRe = 0.5f * (im[a] + im[b]), oddIm = 0.5f * (re[b] - re[a]);
            float x = evenRe + _cos[k] * oddRe - _sin[k] * oddIm, y = evenIm + _cos[k] * oddIm + _sin[k] * oddRe;
            power[k] = x * x + y * y;
        }
    }

    private static void Step(ReadOnlySpan<float> re, ReadOnlySpan<float> im, Span<float> toRe, Span<float> toIm, int radix, int parts, int together, float[] cos, float[] sin)
    {
        int wide = together - together % Vector<float>.Count;
        for (int p = 0, turn = 0; p < parts; p++)
            for (int j = 0; j < radix; j++, turn += radix)
            {
                int to = together * (radix * p + j), from = together * p, apart = together * parts, q = 0;
                for (; q < wide; q += Vector<float>.Count)
                {
                    Vector<float> x = default, y = default;
                    for (int k = 0; k < radix; k++)
                    {
                        Vector<float> a = new(re[(from + k * apart + q)..]), b = new(im[(from + k * apart + q)..]), c = new(cos[turn + k]), s = new(sin[turn + k]);
                        x = Vector.FusedMultiplyAdd(a, c, x) - b * s;
                        y = Vector.FusedMultiplyAdd(a, s, y) + b * c;
                    }
                    x.CopyTo(toRe[(to + q)..]);
                    y.CopyTo(toIm[(to + q)..]);
                }
                for (; q < together; q++)
                {
                    float x = 0, y = 0;
                    for (int k = 0; k < radix; k++)
                    {
                        float a = re[from + k * apart + q], b = im[from + k * apart + q], c = cos[turn + k], s = sin[turn + k];
                        x += a * c - b * s;
                        y += a * s + b * c;
                    }
                    (toRe[to + q], toIm[to + q]) = (x, y);
                }
            }
    }
}
