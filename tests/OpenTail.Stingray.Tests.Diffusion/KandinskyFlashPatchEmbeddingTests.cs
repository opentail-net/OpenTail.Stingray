using OpenTail.Stingray.Diffusion.KandinskyImageSR;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashPatchEmbeddingTests
{
    [Fact]
    public void Forward_ProjectsChannelLastRectangularPatchesInRowOrder()
    {
        var weights = new float[3 * 2 * 3 * 2];
        weights[0] = 1;
        weights[12 + 11] = 2;
        weights[24 + 2] = 1;
        weights[24 + 3] = -1;
        var embedding = new KandinskyFlashPatchEmbedding(2, 3, 2, 3, weights, [0.5f, -1f, 3f]);
        float[] latents = Enumerable.Range(0, 4 * 6 * 2).Select(value => (float)value).ToArray();

        Assert.Equal([0.5f, 33f, 2f, 6.5f, 45f, 2f, 24.5f, 81f, 2f, 30.5f, 93f, 2f],
            embedding.Forward(latents, 4, 6));
    }

    [Fact]
    public void RejectsInvalidDimensionsWeightsAndLatents()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new KandinskyFlashPatchEmbedding(0, 2, 1, 1, [], []));
        Assert.Throws<ArgumentException>(() => new KandinskyFlashPatchEmbedding(2, 2, 1, 1, [1], [0]));
        var embedding = new KandinskyFlashPatchEmbedding(2, 2, 1, 1, [1, 2, 3, 4], [0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => embedding.Forward(new float[6], 3, 2));
        Assert.Throws<ArgumentException>(() => embedding.Forward(new float[3], 2, 2));
    }

    [Fact]
    public void RealGguf_OptInLoadsInputProjection()
    {
        string? path = Environment.GetEnvironmentVariable("OPENTAIL_KANDINSKY_IMAGESR_GGUF");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(path) && File.Exists(path),
            "Set OPENTAIL_KANDINSKY_IMAGESR_GGUF to load the official input projection.");
        using var reader = new KandinskyFlashBlockGgufReader(path!);
        KandinskyFlashPatchEmbedding embedding = reader.LoadPatchEmbedding();
        float[] tokens = embedding.Forward(new float[2 * 2 * 16], 2, 2);
        Assert.Equal(2560, tokens.Length);
        Assert.All(tokens, value => Assert.True(float.IsFinite(value)));
    }
}
