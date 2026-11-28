using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The sink softmax contract (step 6, flint; llama.cpp <c>ggml_soft_max_add_sinks</c>): the sink is one extra denominator term with no
/// value row. Values are hand-computed; the generic attention uses the same helper for layers with <c>attn_sinks.weight</c>.
/// </summary>
public sealed class SinkSoftmaxTests
{
    [Fact]
    public void Sink_EntersTheDenominatorOnly_HandComputed()
    {
        // scores [0, ln 2], sink ln 4. max' = ln 4. Numerators: exp(0 - ln4) = 1/4, exp(ln2 - ln4) = 1/2. Sink term: exp(0) = 1.
        // Denominator 1/4 + 1/2 + 1 = 7/4, so the weights are (1/7, 2/7) and they sum to 3/7, not 1.
        float[] s = [0f, MathF.Log(2f)];
        GptOssGraph.SoftmaxWithSink(s, MathF.Log(4f));
        Assert.Equal(1f / 7f, s[0], 6);
        Assert.Equal(2f / 7f, s[1], 6);
        Assert.Equal(3f / 7f, s[0] + s[1], 6);
    }

    [Fact]
    public void NoSink_MatchesAPlainSoftmax()
    {
        float[] scores = [0.3f, -1.2f, 2.5f];
        double max = Math.Max(0.3, Math.Max(-1.2, 2.5));
        double sum = Math.Exp(0.3 - max) + Math.Exp(-1.2 - max) + Math.Exp(2.5 - max);
        GptOssGraph.SoftmaxWithSink(scores, null);
        Assert.Equal(Math.Exp(0.3 - max) / sum, scores[0], 5);
        Assert.Equal(Math.Exp(-1.2 - max) / sum, scores[1], 5);
        Assert.Equal(Math.Exp(2.5 - max) / sum, scores[2], 5);
    }

    [Fact]
    public void VeryNegativeSink_ContributesNothing()
    {
        float[] withSink = [0.3f, -1.2f, 2.5f];
        float[] plain = [0.3f, -1.2f, 2.5f];
        GptOssGraph.SoftmaxWithSink(withSink, -1e30f);
        GptOssGraph.SoftmaxWithSink(plain, null);
        for (int i = 0; i < plain.Length; i++) Assert.Equal(plain[i], withSink[i], 6);
    }

    [Fact]
    public void LargeSink_AbsorbsTheMass()
    {
        // A sink far above the scores takes almost all the probability, so the key weights go to zero.
        float[] s = [0.3f, -1.2f, 2.5f];
        GptOssGraph.SoftmaxWithSink(s, 80f);
        foreach (var w in s) Assert.True(w < 1e-6f, $"weight {w} should be near zero under a large sink");
    }
}
