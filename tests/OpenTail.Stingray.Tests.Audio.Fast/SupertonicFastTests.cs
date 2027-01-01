using System.Text;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Supertonic;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>Supertonic's text rules and the shared ConvNeXt layer, without the checkpoint.</summary>
public sealed class SupertonicFastTests
{
    [Theory]
    [InlineData("Hello", "Hello.")]
    [InlineData("  Is it\n late ?  ", "Is it late?")]
    [InlineData("“Well”—he said, ‘no’", "\"Well\"-he said,'no'")]
    [InlineData("a/b [c] #1 me@home", "a b c 1 me at home.")]
    [InlineData("Fruit, e.g., figs 🍎☀", "Fruit, for example, figs.")]
    [InlineData("\"\"Yes\"\"", "\"Yes\"")]
    [InlineData("Wait…", "Wait...")]
    [InlineData("é", "e\u0301.")]
    [InlineData(" 🍎 ", "")]
    public void Text_IsTidiedAsTheMakersDoIt(string text, string tidy) => Assert.Equal(tidy, SupertonicText.Tidy(text));

    [Fact]
    public void Characters_BecomeTheirNumbers_AndUnknownOnesAreLeftOut()
    {
        var table = Enumerable.Repeat(-1, 65536).ToArray();
        foreach (char c in "<>/ena b") table[c] = c;
        var text = new SupertonicText(Encoding.UTF8.GetBytes($"[{string.Join(",", table)}]"));
        Assert.Equal("<en>a b</en>".Select(c => (int)c), text.Encode("a% b", "en"));
        Assert.Throws<InvalidDataException>(() => new SupertonicText("[1,2]"u8.ToArray()));
    }

    [Theory]
    [InlineData(null, "en")]
    [InlineData("pt-BR", "pt")]
    [InlineData("KO", "ko")]
    public void ALanguage_IsItsFirstPart(string? asked, string code) => Assert.Equal(code, SupertonicText.Language(asked));

    [Fact]
    public void AnUnknownLanguage_IsRefused() => Assert.Throws<ArgumentException>(() => SupertonicText.Language("zh"));

    /// <summary>The shared ConvNeXt layer against the plain sums, one number at a time.</summary>
    [Theory]
    [InlineData(true, true, 2, 1)]
    [InlineData(false, true, 2, 1)]
    [InlineData(false, false, 1, 1)]
    [InlineData(true, true, 3, 2)]
    public void TheSharedLayer_IsThePlainSums(bool looksAhead, bool repeatEdge, int dilation, int sequences)
    {
        const int Dim = 3, Wide = 5, Kernel = 5, Rows = 8;
        var rng = new Random(5);
        float[] Some(int count) => [.. Enumerable.Range(0, count).Select(_ => rng.NextSingle() * 2 - 1)];
        static void Product(float[] matrix, float[] from, float[] to, int rows, int outDim, int inDim)
        {
            for (int r = 0; r < rows; r++)
                for (int o = 0; o < outDim; o++) to[r * outDim + o] = Enumerable.Range(0, inDim).Sum(i => matrix[o * inDim + i] * from[r * inDim + i]);
        }
        var w = new ConvNextBlock.Weights(Some(Dim * Kernel), Some(Dim), Some(Dim), Some(Dim), Some(Wide), Some(Dim), Some(Dim));
        float[] up = Some(Wide * Dim), down = Some(Dim * Wide), x = Some(Rows * Dim), result = [.. x];
        new ConvNextBlock(w, (from, to, rows) => Product(up, from, to, rows, Wide, Dim), (from, to, rows) => Product(down, from, to, rows, Dim, Wide), dilation, looksAhead, repeatEdge)
            .Apply(result, Rows, new float[x.Length], new float[Rows * Wide], new float[x.Length], sequences);

        int length = Rows / sequences;
        for (int r = 0; r < Rows; r++)
        {
            int first = r / length * length;
            double[] seen = [.. Enumerable.Range(0, Dim).Select(c => w.Bias[c] + Enumerable.Range(0, Kernel).Sum(tap =>
            {
                int from = r - first + (tap - (looksAhead ? Kernel / 2 : Kernel - 1)) * dilation, kept = Math.Clamp(from, 0, length - 1);
                return from == kept || repeatEdge ? (double)w.Taps[c * Kernel + tap] * x[(first + kept) * Dim + c] : 0;
            }))];
            double mean = seen.Average(), size = Math.Sqrt(seen.Average(v => (v - mean) * (v - mean)) + 1e-6);
            double[] normed = [.. seen.Select((v, c) => (v - mean) / size * w.Norm[c] + w.NormBias[c])];
            double[] wide = [.. Enumerable.Range(0, Wide).Select(o => Gelu(w.WideBias[o] + Enumerable.Range(0, Dim).Sum(c => up[o * Dim + c] * normed[c])))];
            for (int c = 0; c < Dim; c++)
                Assert.Equal(x[r * Dim + c] + w.Scale![c] * (w.OutputBias[c] + Enumerable.Range(0, Wide).Sum(o => down[c * Wide + o] * wide[o])), result[r * Dim + c], 1e-5);
        }
    }

    private static double Gelu(double x)
    {
        double z = x / Math.Sqrt(2), term = z, sum = z;
        for (int n = 1; n < 60; n++) sum += (term *= -z * z / n) / (2 * n + 1);
        return 0.5 * x * (1 + 2 / Math.Sqrt(Math.PI) * sum);
    }
}
