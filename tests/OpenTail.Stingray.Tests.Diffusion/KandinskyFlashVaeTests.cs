using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class KandinskyFlashVaeTests
{
    private const float ScalingFactor = 0.3611f;

    [Fact]
    public void RealFluxVae_EncodesAndDecodesKandinskyLatentsOnCpu()
    {
        string? path = Environment.GetEnvironmentVariable("OPENTAIL_KANDINSKY_VAE");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(path) && File.Exists(path),
            "Set OPENTAIL_KANDINSKY_VAE to the bundled FLUX VAE safetensors file.");

        using var weights = SafetensorsLoader.Open(path!);
        using var encoder = new VaeEncoder(weights);
        using var decoder = new VaeDecoder(weights, backend: null, ownsLoader: false);
        const int side = 64;
        var rgb = new float[3 * side * side];
        for (int channel = 0; channel < 3; channel++)
        for (int row = 0; row < side; row++)
        for (int column = 0; column < side; column++)
            rgb[channel * side * side + row * side + column] =
                (channel * 0.2f + row / (float)(side - 1) * 0.3f + column / (float)(side - 1) * 0.5f) *
                (channel == 0 ? 0.7f : 0.5f);

        float[] latent = encoder.Encode(rgb, side, side, latentChannels: 16, scaleOverride: ScalingFactor);
        Assert.Equal(16 * (side / 8) * (side / 8), latent.Length);
        Assert.All(latent, value => Assert.True(float.IsFinite(value)));
        // PyTorch 2.11 and Diffusers 0.40 CPU reference for this input, using the bundled
        // AutoencoderKL, latent_dist.mean and Kandinsky's 0.3611 scaling factor.
        (int Channel, int Y, int X, float Value)[] reference =
        [
            (0, 0, 0, 0.950311422f), (0, 3, 4, 1.173268318f), (3, 7, 7, 1.022137523f),
            (7, 2, 5, 1.069203019f), (15, 4, 1, 2.682912588f)
        ];
        int latentPlane = (side / 8) * (side / 8);
        foreach (var (channel, y, x, value) in reference)
            Assert.InRange(MathF.Abs(latent[channel * latentPlane + y * (side / 8) + x] - value), 0f, 5e-4f);

        float[] decoded = decoder.Decode(latent, side / 8, side / 8,
            scaleOverride: 1f / ScalingFactor, shiftOverride: 0f);
        Assert.Equal(rgb.Length, decoded.Length);
        Assert.All(decoded, value => Assert.True(float.IsFinite(value) && value >= 0f && value <= 1f));
        // PyTorch 2.11 / Diffusers 0.40 CPU reference from decode(latent / 0.3611),
        // converted from [-1, 1] to RGB [0, 1] and clamped as Stingray does.
        (int Channel, int Y, int X, float Value)[] decodedReference =
        [
            (0, 0, 0, 0f), (0, 31, 32, 0.242315173f), (1, 17, 9, 0.133769244f),
            (2, 63, 63, 0.630570412f), (2, 40, 21, 0.363475502f), (1, 0, 63, 0.334948301f)
        ];
        int rgbPlane = side * side;
        foreach (var (channel, y, x, value) in decodedReference)
            Assert.InRange(MathF.Abs(decoded[channel * rgbPlane + y * side + x] - value), 0f, 1e-3f);
    }
}
