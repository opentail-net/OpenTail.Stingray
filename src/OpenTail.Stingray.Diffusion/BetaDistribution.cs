namespace OpenTail.Stingray.Diffusion;

/// <summary>The beta distribution's quantiles, for the noise schedule that is named after it.</summary>
internal static class BetaDistribution
{
    /// <summary>The value below which a share <paramref name="u"/> of the distribution lies.</summary>
    public static double Quantile(double u, double a, double b)
    {
        if (u <= 0) return 0;
        if (u >= 1) return 1;
        double low = 0, high = 1;
        for (int i = 0; i < 60; i++)
        {
            double middle = (low + high) / 2;
            if (Share(middle, a, b) < u) low = middle; else high = middle;
        }
        return (low + high) / 2;
    }

    /// <summary>The share of the distribution below <paramref name="x"/>.</summary>
    internal static double Share(double x, double a, double b)
    {
        // The whole is the part below any point and the part above it, and no gamma function is needed. At this point both parts converge quickly.
        double centre = a / (a + b), whole = Below(centre, a, b) + Below(1 - centre, b, a);
        return x < centre ? Below(x, a, b) / whole : 1 - Below(1 - x, b, a) / whole;
    }

    /// <summary>The integral of t^(a-1) (1-t)^(b-1) from 0 to <paramref name="x"/>, by its continued fraction (Lentz's method).</summary>
    private static double Below(double x, double a, double b)
    {
        if (x <= 0) return 0;
        const double tiny = 1e-300;
        double Safe(double value) => Math.Abs(value) < tiny ? tiny : value;

        double c = 1, d = 1 / Safe(1 - (a + b) * x / (a + 1)), fraction = d;
        for (int m = 1; m <= 500; m++)
        {
            double before = fraction;
            double even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
            d = 1 / Safe(1 + even * d);
            c = Safe(1 + even / c);
            fraction *= d * c;
            double odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
            d = 1 / Safe(1 + odd * d);
            c = Safe(1 + odd / c);
            fraction *= d * c;
            if (Math.Abs(fraction - before) <= 1e-15 * Math.Abs(fraction)) break;
        }
        return Math.Pow(x, a) * Math.Pow(1 - x, b) / a * fraction;
    }
}
