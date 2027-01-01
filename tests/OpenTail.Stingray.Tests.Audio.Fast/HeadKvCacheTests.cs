using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class HeadKvCacheTests
{
    /// <summary>Few positions run on one thread and many on several; both start from a cache that has to grow.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(40)]
    [InlineData(700)]
    public void Attend_MatchesPlainAttention(int positions)
    {
        const int Heads = 4, Dim = 32, Width = Heads * Dim;
        var random = new Random(positions);
        float[] Row() => [.. Enumerable.Range(0, Width).Select(_ => random.NextSingle() * 2 - 1)];
        var cache = new HeadKvCache(Heads, Dim, capacity: 3);
        var keys = new List<float[]>();
        var values = new List<float[]>();
        for (int i = 0; i < positions; i++)
        {
            keys.Add(Row());
            values.Add(Row());
            cache.Append(keys[i], values[i]);
        }
        var query = Row();

        var actual = cache.Attend(query);

        Assert.Equal(positions, cache.Count);
        for (int h = 0; h < Heads; h++)
        {
            var weights = keys.Select(k => Math.Exp(Enumerable.Range(h * Dim, Dim).Sum(d => (double)query[d] * k[d]) / Math.Sqrt(Dim))).ToArray();
            double sum = weights.Sum();
            for (int d = h * Dim; d < (h + 1) * Dim; d++)
                Assert.Equal(values.Select((v, j) => weights[j] / sum * v[d]).Sum(), actual[d], 1e-5);
        }
    }

    [Fact]
    public void Attend_StaysFinite_WhenScoresAreLarge()
    {
        var cache = new HeadKvCache(1, 4);
        cache.Append([100f, 100f, 100f, 100f], [1f, 2f, 3f, 4f]);
        cache.Append([0f, 0f, 0f, 0f], [9f, 9f, 9f, 9f]);
        Assert.Equal([1f, 2f, 3f, 4f], cache.Attend([100f, 100f, 100f, 100f]));
    }

    /// <summary>Two query heads per key-value head, scores as they are, and a query that starts part-way into its array.</summary>
    [Fact]
    public void Attend_SharesKeyHeads_AndWritesAtTheOffset()
    {
        var cache = new HeadKvCache(2, 1, queryHeads: 4, scale: 1f);
        cache.Append([1f, 2f], [10f, 100f]);
        cache.Append([0f, 0f], [20f, 200f]);
        float[] query = [99f, 1f, 2f, 1f, 2f], output = [7f, 7f, 7f, 7f, 7f];

        cache.Attend(query, output, 1);

        static float Mix(float score, float first, float second) => (MathF.Exp(score) * first + second) / (MathF.Exp(score) + 1f);
        Assert.Equal(7f, output[0]);
        Assert.Equal(Mix(1, 10, 20), output[1], 1e-4f);
        Assert.Equal(Mix(2, 10, 20), output[2], 1e-4f);
        Assert.Equal(Mix(2, 100, 200), output[3], 1e-3f);
        Assert.Equal(Mix(4, 100, 200), output[4], 1e-3f);
    }

    /// <summary>A window gives what a cache of the last positions alone gives, however often it has gone round.</summary>
    [Theory]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(23)]
    public void Attend_WithAWindow_SeesTheLastPositionsOnly(int positions)
    {
        const int Heads = 4, Dim = 32, Window = 7;
        var random = new Random(positions);
        float[] Row() => [.. Enumerable.Range(0, Heads * Dim).Select(_ => random.NextSingle() * 2 - 1)];
        HeadKvCache windowed = new(Heads, Dim, capacity: 2, window: Window), lastOnly = new(Heads, Dim);
        for (int i = 0; i < positions; i++)
        {
            float[] key = Row(), value = Row();
            windowed.Append(key, value);
            if (i >= positions - Window) lastOnly.Append(key, value);
        }
        float[] query = Row(), expected = lastOnly.Attend(query), actual = windowed.Attend(query);

        Assert.Equal(Math.Min(positions, Window), windowed.Count);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-5f);
        if (positions >= Window) Assert.Throws<InvalidOperationException>(() => windowed.Truncate(1));
    }

    [Fact]
    public void Truncate_ForgetsLaterPositions()
    {
        var cache = new HeadKvCache(1, 1);
        cache.Append([1f], [5f]);
        cache.Append([1f], [100f]);
        cache.Truncate(1);
        cache.Append([1f], [7f]);
        Assert.Equal(6f, cache.Attend([1f])[0], 1e-5f);
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Truncate(3));
    }
}
