using EngineForwardPass = OpenTail.Stingray.Engine.ForwardPass;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Group-limited MoE routing (llama.cpp <c>build_moe_ffn</c>, used by bailingmoe2): the group step that runs before top-k on the biased
/// selection scores. A group is ranked by the sum of its two best scores, not by its best one.
/// </summary>
public sealed class MoeGroupRoutingTests
{
    private const int Experts = 32;
    private const int Groups = 8;   // 4 experts per group

    private static float[] Scores()
    {
        var score = new float[Experts];
        Array.Fill(score, 0.1f);
        score[4] = 9f;                       // group 1: top-2 sum 9.1, max 9
        score[24] = 5f; score[25] = 5f;      // group 6: top-2 sum 10.0, max 5
        score[16] = 6f;                      // group 4: top-2 sum 6.1, max 6 (wins on max, loses on top-2)
        for (int e = 12; e < 16; e++) score[e] = 0.5f; // group 3: top-2 sum 1.0
        return score;
    }

    [Fact]
    public void KeepsTheGroupsWithTheBestTopTwoSums_AndMasksTheRest()
    {
        var score = Scores();
        var before = (float[])score.Clone();

        EngineForwardPass.MaskUnselectedExpertGroups(score, Experts, Groups, groupsUsed: 2);

        // Top-2 sums: group 6 (10.0) and group 1 (9.1) are kept. A max-based rule would keep group 4 (max 6) instead of group 6 (max 5).
        for (int g = 0; g < Groups; g++)
        {
            bool kept = g == 1 || g == 6;
            for (int e = g * 4; e < (g + 1) * 4; e++)
            {
                if (kept) Assert.Equal(before[e], score[e]);
                else Assert.True(float.IsNegativeInfinity(score[e]), $"expert {e} of group {g} should be masked, was {score[e]}");
            }
        }
    }

    [Fact]
    public void GroupsUsedAtLeastTheGroupCount_MasksNothing()
    {
        var score = Scores();
        var before = (float[])score.Clone();

        EngineForwardPass.MaskUnselectedExpertGroups(score, Experts, Groups, groupsUsed: Groups);

        Assert.Equal(before, score);
    }

    [Fact]
    public void OneGroupKept_LeavesOnlyItsExpertsFinite()
    {
        var score = Scores();

        EngineForwardPass.MaskUnselectedExpertGroups(score, Experts, Groups, groupsUsed: 1);

        int finite = 0;
        for (int e = 0; e < Experts; e++) if (float.IsFinite(score[e])) finite++;
        Assert.Equal(4, finite);                      // group 6 (top-2 sum 10.0) is the only group kept
        for (int e = 24; e < 28; e++) Assert.True(float.IsFinite(score[e]));
    }
}
