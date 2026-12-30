using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanA14BPipelineRealVaeTests : HeavyTestBase
{
    private sealed class ReachedPatchEmbedding : Exception;

    [Fact]
    public void PictureReachesTheI2VPatchProjection()
    {
        string? path = File.Exists(@"F:\_models\diffusion\wan2.1\Wan2.1_VAE.safetensors")
            ? @"F:\_models\diffusion\wan2.1\Wan2.1_VAE.safetensors"
            : OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile("Wan2.1_VAE.safetensors");
        Assert.SkipUnless(path is not null, "Wan2.1_VAE.safetensors is not on this PC");

        const int dim = 128;
        var weights = new MadeUpWeights(
            ("patch_embedding.weight", dim * 36 * 4, 0.01f), ("patch_embedding.bias", dim, 0f),
            ("blocks.0.self_attn.q.weight", 1, 0f),
            ("text_embedding.0.weight", dim * WanModel.TextDim, 0f), ("text_embedding.2.weight", dim * dim, 0f),
            ("blocks.0.cross_attn.k.weight", dim * dim, 0f), ("blocks.0.cross_attn.v.weight", dim * dim, 0f));
        var vae = SafetensorsLoader.Open(path!);
        var model = new WanModel(weights, numLayers: 1, dim: dim, numHeads: 1);
        using var pipeline = new WanPipeline(weights, vae, model, new WanVaeDecoder3D(vae), "synthetic");
        float[]? projected = null;
        model.OnStageCpu = (stage, values) =>
        {
            if (stage != "patchembed") return;
            projected = values;
            throw new ReachedPatchEmbedding(); // Stop before the synthetic transformer blocks.
        };
        var rgb = Enumerable.Range(0, 3 * 16 * 16).Select(i => (i % 17) / 16f).ToArray();
        Assert.Throws<ReachedPatchEmbedding>(() => pipeline.Generate("", width: 16, height: 16, numFrames: 5,
            steps: 1, guidance: 1f, outputPath: null, initImageRgb: rgb, textContext: new float[WanModel.TextDim]));
        Assert.NotNull(projected);
        Assert.Equal(2 * dim, projected.Length);
        Assert.All(projected, value => Assert.True(float.IsFinite(value)));
    }
}
