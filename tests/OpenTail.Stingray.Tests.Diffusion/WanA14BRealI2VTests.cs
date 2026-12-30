using OpenTail.Stingray.Diffusion.Wan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Opt-in real A14B I2V: both quantized experts, their matching adapters, the Wan 2.1 VAE, and a five-picture start-image clip.</summary>
public sealed class WanA14BRealI2VTests : HeavyTestBase
{
    private static string? Find(string name) => OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindModelFile(name);

    [Fact]
    public void PairedExpertsAndLoras_GenerateFiniteI2VFrames()
    {
        string? low = Find("Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf");
        string? high = Find("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf");
        string? vae = Find("Wan2.1_VAE.safetensors");
        string? lowLora = Find("NSFW-22-L-e8.safetensors");
        string? highLora = Find("NSFW-22-H-e8.safetensors");
        Assert.SkipUnless(low is not null && high is not null && vae is not null && lowLora is not null && highLora is not null,
            "Wan A14B I2V experts, Wan 2.1 VAE, and both matching LoRAs are required");

        using var pipeline = WanPipeline.Load(low!, vae!, highNoiseModelPath: high!,
            lowNoiseLoras: [new LoraFile(lowLora!)], highNoiseLoras: [new LoraFile(highLora!)], highNoiseBoundary: 0.8f);
        Assert.True(pipeline.HasHighNoiseTransformer);
        var rgb = new float[3 * 32 * 32];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (i % 251) / 250f;
        var text = new float[WanModel.TextDim];

        var frames = pipeline.Generate("synthetic start-image smoke", width: 32, height: 32, numFrames: 5,
            steps: 4, guidance: 1f, flowShift: 3f, seed: 11, outputPath: null, textContext: text, initImageRgb: rgb);

        Assert.Equal(5, frames.Count);
        Assert.All(frames.SelectMany(frame => frame), value => Assert.True(float.IsFinite(value), "Wan A14B I2V emitted NaN or infinity"));
    }
}
