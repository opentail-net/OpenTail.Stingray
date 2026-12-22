using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Qwen4's compact sparse attention (the default) against the full-row form it replaces: the same result up to rounding, and
/// nothing read from a token that was not selected.
/// </summary>
public sealed class Qwen4ExpCompactAttentionTests
{
    private const int HeadDim = 20, Heads = 3, Offset = 4; // 20: one vector block and a tail

    [Theory]
    [InlineData(1, 1.0)]
    [InlineData(700, 0.1)]
    [InlineData(700, 1.0)]
    public void Compact_GivesTheFullRowsResult_ForOneHeadAndForAGroup(int tokens, double share)
    {
        var (q, keys, vals, selected) = Data(tokens, share);

        float[] full = Group(q, keys, vals, selected, compact: false);
        float[] compact = Group(q, keys, vals, selected, compact: true);

        Assert.Contains(full, v => MathF.Abs(v) > 0.01f);
        for (int i = 0; i < full.Length; i++) Assert.Equal(full[i], compact[i], 1e-5f);
        for (int h = 0; h < Heads; h++)
        {
            var one = new float[HeadDim];
            Qwen4ExpForwardPass.QsaAttendHead(q.AsSpan(h * HeadDim, HeadDim), keys, vals, Offset, HeadDim, tokens, selected, 0.3f,
                new float[tokens], one, compact: true);
            Assert.Equal(compact.AsSpan(h * HeadDim, HeadDim).ToArray(), one); // the same calls in the same order: identical
        }
    }

    [Fact]
    public void Compact_IgnoresTokensThatWereNotSelected()
    {
        var (q, keys, vals, selected) = Data(300, 0.2);
        float[] before = Group(q, keys, vals, selected, compact: true);
        for (int t = 0; t < selected.Length; t++)
            if (!selected[t])
            {
                Array.Fill(keys[t], 50f);
                Array.Fill(vals[t], float.NaN);
            }

        Assert.Equal(before, Group(q, keys, vals, selected, compact: true));
    }

    private static float[] Group(float[] q, List<float[]> keys, List<float[]> vals, bool[] selected, bool compact)
    {
        var output = new float[Heads * HeadDim];
        Qwen4ExpForwardPass.QsaAttendKvGroup(q, 0, Heads, keys, vals, Offset, HeadDim, selected.Length, selected, 0.3f,
            new float[Heads * selected.Length], output, 0, compact);
        return output;
    }

    private static (float[] Q, List<float[]> Keys, List<float[]> Vals, bool[] Selected) Data(int tokens, double share)
    {
        var rng = new Random(11);
        float[] Row(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var keys = Enumerable.Range(0, tokens).Select(_ => Row(Offset + HeadDim)).ToList();
        var vals = Enumerable.Range(0, tokens).Select(_ => Row(Offset + HeadDim)).ToList();
        return (Row(Heads * HeadDim), keys, vals, Enumerable.Range(0, tokens).Select(_ => rng.NextDouble() < share).ToArray());
    }
}
