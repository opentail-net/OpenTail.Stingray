using OpenTail.Stingray.Diffusion.Wan;
using System.Runtime.InteropServices;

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
    public void Wan21Vae_EncodesFirstPictureAndCausalBlankFramesToGoldenNormalizedLatent()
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
        Assert.Equal(32, latent.Length);
        Assert.All(latent, value => Assert.True(float.IsFinite(value), "Wan A14B image latent contains NaN or infinity"));
        Assert.Contains(latent, value => MathF.Abs(value) > 1e-6f);
        Assert.Equal(latent, encoder.Encode(rgb, 8, 8, outputFrames: 5));

        string goldenPath = OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoOrModel(
            "tests/OpenTail.Stingray.Tests.Diffusion/TestData/WanA14bVaeGolden/first-frame-plus-five-pictures.f32")!;
        var expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(goldenPath));
        Assert.Equal(expected.Length, latent.Length);
        double error = 0, referenceEnergy = 0, maxError = 0;
        for (int i = 0; i < latent.Length; i++)
        {
            double delta = latent[i] - expected[i];
            error += delta * delta;
            referenceEnergy += (double)expected[i] * expected[i];
            maxError = Math.Max(maxError, Math.Abs(delta));
        }
        Assert.True(Math.Sqrt(error / referenceEnergy) < 1e-6, $"Wan VAE relative RMS error {Math.Sqrt(error / referenceEnergy):G6}");
        Assert.True(maxError < 2e-6, $"Wan VAE max absolute error {maxError:G6}");
    }
}
