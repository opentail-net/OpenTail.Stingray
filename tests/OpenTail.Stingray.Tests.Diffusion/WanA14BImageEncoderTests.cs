using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class WanA14BImageEncoderTests
{
    [Fact]
    public void Encode_RejectsInvalidPictureShapeBeforeReadingWeights()
    {
        using var weights = new MadeUpWeights();
        using var encoder = new WanA14BImageEncoder(weights);

        Assert.Throws<ArgumentException>(() => encoder.Encode(new float[3 * 8 * 7], 8, 7, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => encoder.Encode(new float[3 * 8 * 8], 8, 8, 2));
    }

}

public sealed class WanA14BImageEncoderRealWeightsTests : HeavyTestBase
{
    [Fact]
    public void Wan21Vae_EncodesAnA14BStartPictureToFiniteLatent()
    {
        string? path = File.Exists(@"F:\_models\diffusion\wan2.1\Wan2.1_VAE.safetensors")
            ? @"F:\_models\diffusion\wan2.1\Wan2.1_VAE.safetensors"
            : OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile("Wan2.1_VAE.safetensors");
        Assert.SkipUnless(path is not null, "Wan2.1_VAE.safetensors is not on this PC");

        using var weights = SafetensorsLoader.Open(path!);
        using var encoder = new WanA14BImageEncoder(weights);
        var rgb = new float[3 * 8 * 8];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (i % 17) / 16f;

        var latent = encoder.Encode(rgb, 8, 8, outputFrames: 5);

        Assert.Equal(16 * 2, latent.Length);
        Assert.All(latent, value => Assert.True(float.IsFinite(value), "Wan A14B image latent contains NaN or infinity"));
        Assert.Contains(latent, value => MathF.Abs(value) > 1e-6f);
    }
}
