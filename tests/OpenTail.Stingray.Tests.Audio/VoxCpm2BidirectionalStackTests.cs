using OpenTail.Stingray.Audio.VoxCpm2;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Made-up weights: sequences run together must give what they give one at a time.</summary>
public sealed class VoxCpm2BidirectionalStackTests
{
    private const int Hidden = VoxCpm2MiniCpmBidirectionalStack.HiddenDim, Ffn = VoxCpm2MiniCpmBidirectionalStack.FfnDim;
    private const int Heads = VoxCpm2MiniCpmBidirectionalStack.NumHeads * VoxCpm2MiniCpmBidirectionalStack.HeadDim;
    private const int KeyValue = VoxCpm2MiniCpmBidirectionalStack.NumKvHeads * VoxCpm2MiniCpmBidirectionalStack.HeadDim;

    [Fact]
    public void Two_sequences_in_one_pass_match_two_passes()
    {
        var random = new Random(3);
        float[] Values(int count, float size)
        {
            var values = new float[count];
            for (int i = 0; i < count; i++) values[i] = (random.NextSingle() * 2 - 1) * size;
            return values;
        }

        var layer = new VoxCpm2MiniCpmLayerWeights
        {
            InputNorm = Values(Hidden, 1), PostNorm = Values(Hidden, 1),
            QProjWeight = Values(Heads * Hidden, 0.05f), OProjWeight = Values(Hidden * Heads, 0.05f),
            KProjWeight = Values(KeyValue * Hidden, 0.05f), VProjWeight = Values(KeyValue * Hidden, 0.05f),
            GateProjWeight = Values(Ffn * Hidden, 0.05f), UpProjWeight = Values(Ffn * Hidden, 0.05f), DownProjWeight = Values(Hidden * Ffn, 0.05f),
        };
        var norm = Values(Hidden, 1);
        const int seqLen = 11; // odd, as in the estimator
        float[][] Sequence() => [.. Enumerable.Range(0, seqLen).Select(_ => Values(Hidden, 1))];
        float[][] first = Sequence(), second = Sequence();

        var together = VoxCpm2MiniCpmBidirectionalStack.Run([.. first, .. second], [layer], norm, seqLen);
        float[][] apart =
        [
            .. VoxCpm2MiniCpmBidirectionalStack.Run(first, [layer], norm, seqLen),
            .. VoxCpm2MiniCpmBidirectionalStack.Run(second, [layer], norm, seqLen),
        ];

        Assert.Equal(2 * seqLen, together.Length);
        for (int t = 0; t < together.Length; t++)
            for (int d = 0; d < Hidden; d++)
                Assert.Equal(apart[t][d], together[t][d], 1e-4f);
    }
}
