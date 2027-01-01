using OpenTail.Stingray.Audio.VoxCpm2;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary>Structural tests for <see cref="VoxCpm2StepProjection"/>.</summary>
public sealed class VoxCpm2StepProjectionTests
{
    private static VoxCpm2StepProjectionWeights MakeWeights(Random rng, int hiddenDim, int ditHiddenDim, int latentDim, int levels = 9, bool joins = true)
    {
        float[] Rand(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 0.1 - 0.05)).ToArray();
        var tensors = new Dictionary<string, float[]>
        {
            ["weights/fsq_layer.in_proj.weight"] = Rand(latentDim * hiddenDim),
            ["weights/fsq_layer.in_proj.bias"] = Rand(latentDim),
            ["weights/fsq_layer.out_proj.weight"] = Rand(hiddenDim * latentDim),
            ["weights/fsq_layer.out_proj.bias"] = Rand(hiddenDim),
            ["weights/fusion_concat_proj.weight"] = Rand(hiddenDim * hiddenDim * 2),
            ["weights/fusion_concat_proj.bias"] = Rand(hiddenDim),
            ["weights/lm_to_dit_proj.weight"] = Rand(ditHiddenDim * hiddenDim),
            ["weights/lm_to_dit_proj.bias"] = Rand(ditHiddenDim),
            ["weights/res_to_dit_proj.weight"] = Rand(ditHiddenDim * hiddenDim),
            ["weights/res_to_dit_proj.bias"] = Rand(ditHiddenDim),
            ["weights/stop_proj.weight"] = Rand(hiddenDim * hiddenDim),
            ["weights/stop_proj.bias"] = Rand(hiddenDim),
            ["weights/stop_head.weight"] = Rand(2 * hiddenDim),
        };
        return VoxCpm2StepProjectionWeights.Load(name => tensors[name], levels, joins);
    }

    [Fact]
    public void EachPart_HasItsShape_AndIsFinite()
    {
        const int hiddenDim = 16, ditHiddenDim = 24, latentDim = 4;
        var rng = new Random(1);
        var w = MakeWeights(rng, hiddenDim, ditHiddenDim, latentDim);
        float[] state = [.. Enumerable.Range(0, hiddenDim).Select(_ => (float)(rng.NextDouble() * 2 - 1))], other = [.. state.Reverse()];

        float[][] conditions = VoxCpm2StepProjection.Conditions(w, state, other);
        Assert.Equal(2, conditions.Length);
        Assert.All(conditions, row => Assert.Equal(ditHiddenDim, row.Length));
        float[] rounded = VoxCpm2StepProjection.Round(w, state), input = VoxCpm2StepProjection.ResidualInput(w, rounded, other), stop = VoxCpm2StepProjection.StopLogits(w, state);
        Assert.Equal(hiddenDim, rounded.Length);
        Assert.Equal(hiddenDim, input.Length);
        Assert.Equal(2, stop.Length);
        Assert.All([.. conditions, rounded, input, stop], row => Assert.All(row, v => Assert.True(float.IsFinite(v))));
    }

    /// <summary>The first VoxCPM has no weights for joining: the residual network reads the sum, and the sound network one row, the sum of the two projections.</summary>
    [Fact]
    public void WithoutWeightsForJoining_ThePartsAreAddedUp()
    {
        const int size = 8;
        var joined = MakeWeights(new Random(3), size, size, size);
        var w = MakeWeights(new Random(3), size, size, size, joins: false);
        float[] state = [1, 2, 3, 4, 5, 6, 7, 8], other = [8, 7, 6, 5, 4, 3, 2, 1];

        Assert.All(VoxCpm2StepProjection.ResidualInput(w, state, other), v => Assert.Equal(9, v));
        float[][] two = VoxCpm2StepProjection.Conditions(joined, state, other);
        float[] one = Assert.Single(VoxCpm2StepProjection.Conditions(w, state, other));
        for (int i = 0; i < size; i++) Assert.Equal(two[0][i] + two[1][i], one[i], 5);
    }

    /// <summary>With matrices that only copy, the rounded values themselves come out: whole steps of a level, whatever the size of the state.</summary>
    [Fact]
    public void Round_GivesWholeLevels()
    {
        const int size = 4, levels = 8;
        var w = MakeWeights(new Random(2), size, size, size, levels);
        for (int i = 0; i < size * size; i++) w.FsqInProjWeight[i] = w.FsqOutProjWeight[i] = i % (size + 1) == 0 ? 1 : 0;
        Array.Clear(w.FsqInProjBias);
        Array.Clear(w.FsqOutProjBias);
        float[] rounded = VoxCpm2StepProjection.Round(w, [0.3f, -0.9f, 20f, 0.01f]);
        Assert.Equal([2f / 8, -6f / 8, 1f, 0f], rounded); // tanh 0.291, -0.716, 1 and 0.01, in eighths
    }
}
