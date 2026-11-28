using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// The sigmoid router (step 7, flint; llama.cpp 36d818e16 <c>build_moe_ffn</c> with <c>LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID</c>):
/// experts are chosen by <c>sigmoid(logits) + bias</c>, weighted by the unbiased sigmoid, and normalised by their sum with llama's floor.
/// Expected values are computed from the sigmoid formula in the test, not from the implementation.
/// </summary>
public sealed unsafe class SigmoidRouteTests
{
    private static float Sig(float x) => 1f / (1f + MathF.Exp(-x));

    [Fact]
    public void TopK_ByScore_WeightsNormalisedOverTheChosenExperts()
    {
        float[] probs = [Sig(0f), Sig(1f), Sig(-1f), Sig(2f)];   // top-2 are experts 3 and 1
        int[] sel = new int[2];
        float[] w = new float[2];
        fixed (float* p = probs)
            OpenTail.Stingray.Engine.ForwardPass.SigmoidTopKRoute(p, null, 4, 0, 0, sel, w, normalize: true);

        Assert.Equal(new[] { 3, 1 }, sel);
        float total = Sig(2f) + Sig(1f);
        Assert.Equal(Sig(2f) / total, w[0], 5);
        Assert.Equal(Sig(1f) / total, w[1], 5);
    }

    [Fact]
    public void Bias_ChangesTheChoice_ButTheWeightsStayUnbiased()
    {
        float[] probs = [Sig(0f), Sig(1f), Sig(-1f), Sig(2f)];
        float[] bias = [0f, 1f, 0f, -1f];   // boosts expert 1 and penalises expert 3, for selection only
        int[] sel = new int[2];
        float[] w = new float[2];
        fixed (float* p = probs)
        fixed (float* b = bias)
            OpenTail.Stingray.Engine.ForwardPass.SigmoidTopKRoute(p, b, 4, 0, 0, sel, w, normalize: true);

        Assert.Equal(new[] { 1, 0 }, sel);
        float total = Sig(1f) + Sig(0f);
        Assert.Equal(Sig(1f) / total, w[0], 5);
        Assert.Equal(Sig(0f) / total, w[1], 5);
    }

    [Fact]
    public void WithoutNormalisation_WeightsAreTheRawProbabilities()
    {
        float[] probs = [Sig(0f), Sig(1f), Sig(-1f), Sig(2f)];
        int[] sel = new int[2];
        float[] w = new float[2];
        fixed (float* p = probs)
            OpenTail.Stingray.Engine.ForwardPass.SigmoidTopKRoute(p, null, 4, 0, 0, sel, w, normalize: false);

        Assert.Equal(Sig(2f), w[0], 6);
        Assert.Equal(Sig(1f), w[1], 6);
    }

    [Fact]
    public void SmallSum_IsDividedByLlamasFloor_NotByTheSum()
    {
        // Top-2 are 4e-6 and 3e-6, sum 7e-6, below the 6.103515625e-5 floor. llama divides by the floor.
        float[] probs = [1e-6f, 2e-6f, 3e-6f, 4e-6f];
        int[] sel = new int[2];
        float[] w = new float[2];
        fixed (float* p = probs)
            OpenTail.Stingray.Engine.ForwardPass.SigmoidTopKRoute(p, null, 4, 0, 0, sel, w, normalize: true);

        Assert.Equal(new[] { 3, 2 }, sel);
        Assert.Equal(4e-6f / 6.103515625e-5f, w[0], 6);
        Assert.Equal(3e-6f / 6.103515625e-5f, w[1], 6);
    }
}
