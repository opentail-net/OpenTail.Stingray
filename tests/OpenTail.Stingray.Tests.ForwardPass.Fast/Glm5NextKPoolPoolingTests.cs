using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The GLM-5 K-pool pooled key (<see cref="Glm5NextForwardPass.PoolTokens"/>) against the reference formula in ExLlamaV3
/// (<c>_update_pool_plane</c>, <c>mla_attn.py</c>): per channel, a softmax over the pool members of (gate score + APE row),
/// then the probability-weighted sum of the member keys. The expected values are computed here in double precision from
/// that formula, not with PoolTokens' own loop. This pins the formula and its axes (softmax over members, APE indexed by
/// member row with the head dimension fastest); it is not a numerical run of the reference.
/// </summary>
public sealed class Glm5NextKPoolPoolingTests
{
    private const int HeadDim = 3;
    private const int KPool = 4;

    private static readonly float[][] Keys =
    [
        [1f, 0f, 2f],
        [0f, 1f, 0f],
        [3f, 3f, 3f],
        [-1f, 2f, 0.5f],
    ];

    private static readonly float[][] Gates =
    [
        [0f, 0f, 0f],
        [0.5f, -0.5f, 0f],
        [1f, 1f, 1f],
        [-2f, 0.3f, 0.7f],
    ];

    // APE in the GGUF shape [headDim, kpool]: member row r occupies Ape[r * HeadDim .. r * HeadDim + HeadDim).
    private static readonly float[] Ape =
    [
        0f, 0f, 0f,
        0.1f, 0.2f, 0.3f,
        -0.4f, 0f, 0.4f,
        0.5f, -0.5f, 0.25f,
    ];

    [Fact]
    public unsafe void PoolTokens_MatchesTheReferenceFormula_PerChannelOverMembers()
    {
        float[] got;
        fixed (float* ape = Ape)
            got = Glm5NextForwardPass.PoolTokens(Staging(), ape, HeadDim);

        for (int d = 0; d < HeadDim; d++)
            Assert.Equal(ReferenceChannel(d), (double)got[d], 6);
    }

    [Fact]
    public unsafe void PoolTokens_OutputIsAConvexCombinationOfTheMembers_PerChannel()
    {
        float[] got;
        fixed (float* ape = Ape)
            got = Glm5NextForwardPass.PoolTokens(Staging(), ape, HeadDim);

        for (int d = 0; d < HeadDim; d++)
        {
            float min = float.PositiveInfinity, max = float.NegativeInfinity;
            for (int r = 0; r < KPool; r++)
            {
                min = Math.Min(min, Keys[r][d]);
                max = Math.Max(max, Keys[r][d]);
            }
            Assert.InRange(got[d], min - 1e-6f, max + 1e-6f);
        }
    }

    private static List<(float[] Key, float[] Gate)> Staging()
    {
        var staging = new List<(float[] Key, float[] Gate)>(KPool);
        for (int r = 0; r < KPool; r++)
            staging.Add((Keys[r], Gates[r]));
        return staging;
    }

    /// <summary>Softmax over the pool members of (gate + APE row), then the weighted sum of the member keys, for channel d.</summary>
    private static double ReferenceChannel(int d)
    {
        double max = double.NegativeInfinity;
        for (int r = 0; r < KPool; r++)
            max = Math.Max(max, Gates[r][d] + Ape[r * HeadDim + d]);

        double denom = 0;
        for (int r = 0; r < KPool; r++)
            denom += Math.Exp(Gates[r][d] + Ape[r * HeadDim + d] - max);

        double pooled = 0;
        for (int r = 0; r < KPool; r++)
        {
            double prob = Math.Exp(Gates[r][d] + Ape[r * HeadDim + d] - max) / denom;
            pooled += prob * Keys[r][d];
        }
        return pooled;
    }
}
