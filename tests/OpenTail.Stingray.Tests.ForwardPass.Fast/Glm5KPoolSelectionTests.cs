using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// GLM-5 K-pool selection (<see cref="Glm5KPoolSelection"/>) against the ExLlamaV3 reference formula (<c>_indexer_topk_kpool</c>,
/// <c>dsa_indexer_scores</c>): pool causality, the raw tail of the incomplete pool, and the top-(topK / kpool) pool budget.
/// Expected values come from a double-precision evaluation written here, not from the code under test. This pins the
/// formula and its boundaries on fixed small cases; it is not a numerical run of the reference.
/// </summary>
public sealed class Glm5KPoolSelectionTests
{
    private const int NumHeads = 2;
    private const int HeadDim = 3;
    private const int KPool = 4;

    // Indexer query [numHeads * headDim]: head 0 = (1,0,0), head 1 = (0,1,0).
    private static readonly float[] Q = [1f, 0f, 0f, 0f, 1f, 0f];

    // Six complete pools, each a pooled key [headDim].
    private static readonly float[][] PooledKeys =
    [
        [2f, 0f, 0f],
        [0f, 3f, 0f],
        [1f, 1f, 0f],
        [-1f, 0f, 2f],
        [0f, -2f, 1f],
        [3f, 3f, 0f],
    ];

    // Raw head weights, before the 1/sqrt(headDim * numHeads) scale. The negative weight makes some pools' sums negative.
    private static readonly float[] RawWeights = [1f, -0.5f];

    [Fact]
    public void ScorePools_MatchesTheReferenceFormula()
    {
        float[] got = Glm5KPoolSelection.ScorePools(Q, PooledKeys, RawWeights, NumHeads, HeadDim);

        Assert.Equal(PooledKeys.Length, got.Length);
        for (int p = 0; p < PooledKeys.Length; p++)
            Assert.Equal(ReferenceScore(p), (double)got[p], 5);
    }

    [Fact]
    public void SelectPools_KeepsTheTopPoolsByScore()
    {
        // Reference scores: p0 2s, p5 1.5s, p2 0.5s, the rest 0 or below, with s = 1/sqrt(6). Top 3 = {0, 2, 5}.
        int[] chosen = Glm5KPoolSelection.SelectPools(Q, PooledKeys, RawWeights, NumHeads, HeadDim, topKPools: 3);

        Assert.Equal([0, 2, 5], chosen);
    }

    [Fact]
    public void SelectPools_ClampsTheBudgetToThePoolCount()
    {
        int[] chosen = Glm5KPoolSelection.SelectPools(Q, PooledKeys, RawWeights, NumHeads, HeadDim, topKPools: 99);

        Assert.Equal([0, 1, 2, 3, 4, 5], chosen);
    }

    [Fact]
    public void SelectPools_WithNoPoolsOrNoBudget_ReturnsNothing()
    {
        Assert.Empty(Glm5KPoolSelection.SelectPools(Q, [], RawWeights, NumHeads, HeadDim, topKPools: 3));
        Assert.Empty(Glm5KPoolSelection.SelectPools(Q, PooledKeys, RawWeights, NumHeads, HeadDim, topKPools: 0));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(2, 0)]
    [InlineData(3, 1)]
    [InlineData(6, 1)]
    [InlineData(7, 2)]
    public void CompletePools_IsTheCausalPoolBound(int qPos, int expected)
    {
        Assert.Equal(expected, Glm5KPoolSelection.CompletePools(qPos, KPool));
    }

    [Fact]
    public void TailTokens_AreTheVisibleTokensAfterTheLastCompletePool()
    {
        // vis = qPos + 1; the tail is vis % 4 raw tokens ending at qPos, starting at the last pool boundary.
        Assert.Equal([0], Glm5KPoolSelection.TailTokens(0, KPool, tailEnabled: true));
        Assert.Equal([0, 1], Glm5KPoolSelection.TailTokens(1, KPool, tailEnabled: true));
        Assert.Equal([0, 1, 2], Glm5KPoolSelection.TailTokens(2, KPool, tailEnabled: true));
        Assert.Empty(Glm5KPoolSelection.TailTokens(3, KPool, tailEnabled: true));
        Assert.Equal([4], Glm5KPoolSelection.TailTokens(4, KPool, tailEnabled: true));
        Assert.Equal([4, 5], Glm5KPoolSelection.TailTokens(5, KPool, tailEnabled: true));
        Assert.Equal([4, 5, 6], Glm5KPoolSelection.TailTokens(6, KPool, tailEnabled: true));
        Assert.Empty(Glm5KPoolSelection.TailTokens(7, KPool, tailEnabled: true));
        Assert.Equal([8], Glm5KPoolSelection.TailTokens(8, KPool, tailEnabled: true));
    }

    [Fact]
    public void TailTokens_AreEmptyWhenDisabledOrWithoutPools()
    {
        Assert.Empty(Glm5KPoolSelection.TailTokens(5, KPool, tailEnabled: false));
        Assert.Empty(Glm5KPoolSelection.TailTokens(5, 1, tailEnabled: true));
    }

    /// <summary>sum_h w[h] * relu(q[h] . k_p) * 1/sqrt(headDim * numHeads), in double precision, for pool p.</summary>
    private static double ReferenceScore(int p)
    {
        double scale = 1.0 / Math.Sqrt(HeadDim * NumHeads);
        double sum = 0;
        for (int h = 0; h < NumHeads; h++)
        {
            double dot = 0;
            for (int d = 0; d < HeadDim; d++) dot += Q[h * HeadDim + d] * PooledKeys[p][d];
            sum += Math.Max(0.0, dot) * RawWeights[h] * scale;
        }
        return sum;
    }
}
