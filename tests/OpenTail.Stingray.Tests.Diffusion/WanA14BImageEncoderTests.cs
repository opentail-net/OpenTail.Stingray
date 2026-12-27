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

public sealed class WanA14BLoRAWeightsTests : HeavyTestBase
{
    private const string Root = @"F:\_models\video\wan2.2-a14b";

    [Theory]
    [InlineData(@"LowNoise\Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", "NSFW-22-L-e8.safetensors")]
    [InlineData(@"HighNoise\Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "NSFW-22-H-e8.safetensors")]
    public void WanLora_MapsAllFourHundredMatricesToItsMatchingExpert(string checkpoint, string adapter)
    {
        using var weights = WanLoraWeights.Open(Path.Combine(Root, checkpoint), new LoraFile(Path.Combine(Root, adapter)));
        Assert.Equal(400, ((WanLoraWeights)weights).AdaptedWeightCount);
        Assert.True(weights.TryGetRaw("blocks.0.self_attn.q.weight", out _, out _, out _, out _, out _));
        Assert.True(weights.TryGetRaw("blocks.0.modulation", out _, out _, out _, out _, out _));
    }

    [Fact]
    public void WanLora_ReadAddsItsLowRankDeltaToTheMatchingQuantizedWeight()
    {
        string checkpoint = Path.Combine(Root, @"LowNoise\Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf");
        string adapter = Path.Combine(Root, "NSFW-22-L-e8.safetensors");
        const string target = "blocks.0.self_attn.q.weight";
        using var originalWeights = GgufWeightLoader.Open(checkpoint);
        using var loraWeights = WanLoraWeights.Open(checkpoint, new LoraFile(adapter));

        float[] original = originalWeights.ReadF32(target);
        float[] adapted = loraWeights.ReadF32(target);

        Assert.Equal(original.Length, adapted.Length);
        Assert.All(adapted, value => Assert.True(float.IsFinite(value), "LoRA-applied Wan weight contains NaN or infinity"));
        Assert.Contains(Enumerable.Range(0, adapted.Length), i => original[i] != adapted[i]);
    }

    [Fact]
    public void WanLora_AddsItsDeltaAfterTheBaseQuantizedLinear()
    {
        string checkpoint = Path.Combine(Root, @"LowNoise\Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf");
        using var originalWeights = GgufWeightLoader.Open(checkpoint);
        using var loraWeights = WanLoraWeights.Open(checkpoint, new LoraFile(Path.Combine(Root, "NSFW-22-L-e8.safetensors")));
        using var originalCache = new QuantizedWeightCache(originalWeights, budgetBytes: 0);
        using var loraCache = new QuantizedWeightCache(loraWeights, budgetBytes: 0);
        const string target = "blocks.0.self_attn.q.weight";
        const int dim = 5120;
        var input = Enumerable.Range(0, dim).Select(i => (i % 13 - 6) / 13f).ToArray();

        var original = originalCache.Linear(target, input, [], 1, dim, dim);
        var adapted = loraCache.Linear(target, input, [], 1, dim, dim);
        var mergedWeight = loraWeights.ReadF32(target);
        var expected = new float[dim];
        DiffusionOps.Linear(input, mergedWeight, [], expected, 1, dim, dim);

        Assert.Equal(original.Length, adapted.Length);
        Assert.Contains(Enumerable.Range(0, adapted.Length), i => original[i] != adapted[i]);
        double error = 0, energy = 0;
        for (int i = 0; i < adapted.Length; i++)
        {
            double delta = adapted[i] - expected[i];
            error += delta * delta;
            energy += (double)expected[i] * expected[i];
        }
        Assert.True(Math.Sqrt(error / energy) < 1e-3, $"LoRA linear relative RMS error {Math.Sqrt(error / energy):G6}");
    }

    [Fact]
    public void WanA14B_LoadsThePairedExpertsWithTheirSeparateLoras()
    {
        string low = Path.Combine(Root, @"LowNoise\Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf");
        string high = Path.Combine(Root, @"HighNoise\Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf");
        string vae = @"F:\_models\diffusion\wan2.1\Wan2.1_VAE.safetensors";
        using var pipeline = WanPipeline.Load(low, vae, highNoiseModelPath: high,
            lowNoiseLora: new LoraFile(Path.Combine(Root, "NSFW-22-L-e8.safetensors")),
            highNoiseLora: new LoraFile(Path.Combine(Root, "NSFW-22-H-e8.safetensors")));

        Assert.True(pipeline.HasHighNoiseTransformer);
        Assert.Equal((40, 3.5f, 5f), pipeline.Defaults);
    }

    [Fact]
    public void WanA14B_I2VPair_GeneratesFinitePicturesFromAStartImage()
    {
        string low = Path.Combine(Root, @"LowNoise\Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf");
        string high = Path.Combine(Root, @"HighNoise\Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf");
        string vae = @"F:\_models\diffusion\wan2.1\Wan2.1_VAE.safetensors";
        using var pipeline = WanPipeline.Load(low, vae, highNoiseModelPath: high,
            lowNoiseLora: new LoraFile(Path.Combine(Root, "NSFW-22-L-e8.safetensors")),
            highNoiseLora: new LoraFile(Path.Combine(Root, "NSFW-22-H-e8.safetensors")));
        var rgb = new float[3 * 128 * 128];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (i % 251) / 250f;
        var text = new float[WanPipeline.TextRows * WanModel.TextDim];
        string outputPath = Path.Combine(Path.GetTempPath(), "wan-a14b-smoke-" + Guid.NewGuid().ToString("N"), "smoke.mp4");

        try
        {
            var frames = pipeline.Generate("synthetic pipeline smoke", width: 128, height: 128, numFrames: 5, steps: 2,
                guidance: 1f, flowShift: 5f, seed: 11, outputPath: outputPath, textContext: text, initImageRgb: rgb);

            Assert.Equal(5, frames.Count);
            Assert.All(frames.SelectMany(frame => frame), value =>
                Assert.True(float.IsFinite(value), "Wan A14B emitted NaN or infinity"));
            Assert.True(File.Exists(outputPath), "Wan A14B smoke did not export its video file");
        }
        finally
        {
            string? directory = Path.GetDirectoryName(outputPath);
            if (directory is not null && Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }
}
