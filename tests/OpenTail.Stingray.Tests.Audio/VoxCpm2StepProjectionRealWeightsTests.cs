using OpenTail.Stingray.Audio.Rvc;
using OpenTail.Stingray.Audio.VoxCpm2;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>Real-weight smoke test for <see cref="VoxCpm2StepProjection"/>.</summary>
public sealed class VoxCpm2StepProjectionRealWeightsTests : HeavyTestBase
{
    private static string? FindRepoFile(string relPath) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel(relPath);


    // Real config: lm.hidden_size=2048, dit hidden_dim (see dit_config, not yet fully dumped --
    // use a conservative real value confirmed via encoder_config's shared hidden_dim=256 pattern;
    // fall back to hiddenDim itself if unknown -- shape mismatches would throw and fail loudly).
    private const int HiddenDim = 2048;

    [Fact]
    public void Run_OnRealCheckpoint_ProducesFiniteOutput()
    {
        string? path = FindRepoFile("models/_models/voxcpm2/VoxCPM2-GGUF/voxcpm2-q8_0.gguf");
        Assert.SkipUnless(path != null, "voxcpm2-q8_0.gguf not found");

        using var model = GgufModel.Open(path!);
        var source = new RvcPackedTensorSource(model);
        var w = VoxCpm2StepProjectionWeights.Load(source.GetTensor);

        var rng = new Random(9);
        float[] Rand() => Enumerable.Range(0, HiddenDim).Select(_ => (float)(rng.NextDouble() * 0.2 - 0.1)).ToArray();

        float[] state = Rand(), rounded = VoxCpm2StepProjection.Round(w, state);
        float[][] conditions = VoxCpm2StepProjection.Conditions(w, state, Rand());
        float[] input = VoxCpm2StepProjection.ResidualInput(w, rounded, Rand()), stop = VoxCpm2StepProjection.StopLogits(w, state);
        Assert.Equal(HiddenDim, rounded.Length);
        Assert.Equal(HiddenDim, input.Length);
        Assert.All(conditions, row => Assert.Equal(VoxCpm2Generator.DitHiddenDim, row.Length));
        Assert.Equal(2, stop.Length);
        Assert.All([.. conditions, rounded, input, stop], row => Assert.All(row, v => Assert.True(float.IsFinite(v))));
    }
}
