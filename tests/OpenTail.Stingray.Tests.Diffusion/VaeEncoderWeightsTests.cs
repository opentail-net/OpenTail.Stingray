using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.SDXL;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// The encoder on checkpoints that keep the VAE under a prefix. Until 2026-12-22 it dropped every convolution bias of those files without an
/// error, padded its strided convolutions on the wrong sides, and scaled SDXL latents with SD 1.5's factor.
/// </summary>
public sealed class VaeEncoderWeightsTests
{
    [Theory]
    [InlineData("")]
    [InlineData("first_stage_model.")]
    [InlineData("vae.")]
    public void Encode_UsesTheBias_AndTheCheckpointsScale(string prefix)
    {
        // Every tensor is zero except the last convolution's bias, so the latent is that bias times the scale.
        using var weights = new BiasOnlyWeights(prefix);
        using var encoder = new VaeEncoder(weights);

        var latent = encoder.Encode(new float[3 * 32 * 32], 32, 32, scaleOverride: SdxlPipeline.VaeScalingFactor);
        var byDefault = encoder.Encode(new float[3 * 32 * 32], 32, 32);

        Assert.Equal(4 * 4 * 4, latent.Length);
        Assert.All(latent, v => Assert.Equal(2f * 0.13025f, v, 1e-5f));
        Assert.All(byDefault, v => Assert.Equal(2f * 0.18215f, v, 1e-5f));
    }

    [Fact]
    public void Attention_AppliesTheBiasOfEveryProjection()
    {
        // Two positions, two channels. x is one plane per channel: position 0 = (1, 0), position 1 = (0, 1).
        float[] x = [1, 0, 0, 1], one = [1, 0, 0, 1], none = [0, 0, 0, 0];

        // Zero weights: the attention returns v's bias, and the output adds its own.
        var constant = VaeDecoder.ComputeSpatialSelfAttn(x, x, none, none, none, one, null, null, [1, 2], [10, 20], 1, 2, 1, 2);
        Assert.Equal([12f, 11f, 22f, 23f], constant);

        // q is its bias alone, so both positions look mostly at position 0; without that bias they would look at both equally.
        var steered = VaeDecoder.ComputeSpatialSelfAttn(x, x, none, one, one, one, [20, 0], null, null, null, 1, 2, 1, 2);
        Assert.Equal(2f, steered[0], 1e-3f);
        Assert.Equal(1f, steered[1], 1e-3f);

        // k's bias shifts every score of a row equally, so it cannot change the result. It is applied because the reference applies it.
        var shifted = VaeDecoder.ComputeSpatialSelfAttn(x, x, one, one, one, one, null, [3, 5], null, null, 1, 2, 1, 2);
        var plain = VaeDecoder.ComputeSpatialSelfAttn(x, x, one, one, one, one, null, null, null, null, 1, 2, 1, 2);
        for (int i = 0; i < plain.Length; i++) Assert.Equal(plain[i], shifted[i], 1e-5f);
    }

    private sealed class BiasOnlyWeights(string prefix) : IWeightLoader
    {
        private static readonly float[] s_zeros = new float[512 * 512 * 9];

        public bool Contains(string name) =>
            name.StartsWith(prefix, StringComparison.Ordinal)
            && (name.AsSpan(prefix.Length).StartsWith("encoder.") || name.AsSpan(prefix.Length).StartsWith("quant_conv."))
            && (name.EndsWith(".weight", StringComparison.Ordinal) || name.EndsWith(".bias", StringComparison.Ordinal));

        public float[] ReadF32(string name)
        {
            if (!Contains(name)) throw new KeyNotFoundException(name);
            return name.EndsWith("quant_conv.bias", StringComparison.Ordinal) ? [.. Enumerable.Repeat(2f, 8)] : s_zeros;
        }

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }

        public void Dispose() { }
    }
}

/// <summary>A picture encoded and decoded again with a real VAE must come back as the same picture, in the same place.</summary>
public sealed class VaeEncoderRoundTripTests(ITestOutputHelper output) : HeavyTestBase
{
    [Fact]
    public void SdxlTurbo_RoundTrip_ReturnsThePicture()
    {
        using var weights = Open("sd_xl_turbo_1.0_fp16.safetensors");
        AssertRoundTrip(weights, new PrefixWeightLoader(weights, "first_stage_model."), device: null, latentChannels: 4, SdxlPipeline.VaeScalingFactor);
    }

    /// <summary>Its converter has the diffusers names, and 32 channels.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Flux2_RoundTrip_ReturnsThePicture(bool onGpu)
    {
        using var weights = Open("flux2-vae.safetensors");
        using var device = onGpu ? new Vulkan.VulkanBackend() : null;
        AssertRoundTrip(weights, weights, device, latentChannels: 32, scale: 1f);
    }

    private static SafetensorsLoader Open(string file)
    {
        string? path = OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(file);
        if (path is null) Assert.Skip($"{file} not found.");
        return SafetensorsLoader.Open(path);
    }

    private void AssertRoundTrip(IWeightLoader forEncoder, IWeightLoader forDecoder, IComputeBackend? device, int latentChannels, float scale)
    {
        const int side = 256;
        var rgb = Picture(side);
        using var encoder = new VaeEncoder(forEncoder, device);
        var latent = encoder.Encode(rgb, side, side, latentChannels, scaleOverride: scale);
        using var decoder = new VaeDecoder(forDecoder, device, ownsLoader: false);
        var back = decoder.Decode(latent, side / 8, side / 8, 1f / scale, 0f);

        double error = 0;
        for (int i = 0; i < rgb.Length; i++) error += (rgb[i] - back[i]) * (double)(rgb[i] - back[i]);
        double psnr = 10 * Math.Log10(rgb.Length / error);
        double mean = latent.Average(), deviation = Math.Sqrt(latent.Average(v => (v - mean) * (v - mean)));
        output.WriteLine($"PSNR {psnr:F2} dB, latent standard deviation {deviation:F3}");
        Assert.True(psnr > 36, $"PSNR {psnr:F2} dB");
    }

    /// <summary>A soft colour ramp with a hard-edged disc and bar, so both a colour error and a shift of the picture show.</summary>
    private static float[] Picture(int side)
    {
        var rgb = new float[3 * side * side];
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++)
            {
                float u = x / (float)side, v = y / (float)side;
                bool disc = (x - 90) * (x - 90) + (y - 110) * (y - 110) < 50 * 50, bar = x is > 170 and < 200;
                int i = y * side + x;
                rgb[i] = disc ? 0.85f : bar ? 0.1f : 0.3f + 0.4f * u;
                rgb[side * side + i] = disc ? 0.15f : bar ? 0.6f : 0.3f + 0.4f * v;
                rgb[2 * side * side + i] = disc ? 0.2f : bar ? 0.2f : 0.5f;
            }
        return rgb;
    }
}
