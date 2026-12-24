using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.QwenImage21;
using OpenTail.Stingray.Tests.Audio;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Qwen-Image 2.1 Turbo's stages one at a time on the real files, for comparing with a reference. Inputs and outputs are raw
/// little-endian float32 files named by STINGRAY_QWENIMAGE21_* variables; without them the inputs are made up.
/// </summary>
public sealed class QwenImage21StageTests : HeavyTestBase
{
    private readonly ITestOutputHelper _output;

    public QwenImage21StageTests(ITestOutputHelper output) => _output = output;

    private static string Require(string folder, string file)
    {
        string? path = AudioTestPaths.FindModelFile(file) ?? AudioTestPaths.FindModelFile($"diffusion/{folder}/{file}");
        Assert.SkipUnless(path is not null, $"{file} not found in any _models folder");
        return path!;
    }

    private static int Setting(string name, int fallback) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), out int value) ? value : fallback;

    private void Report(string label, float[] values)
    {
        Assert.All(values, v => Assert.True(float.IsFinite(v)));
        double mean = values.Average(v => (double)v), variance = values.Average(v => (v - mean) * (v - mean));
        _output.WriteLine($"{label}: {values.Length} values, mean {mean:F4}, deviation {Math.Sqrt(variance):F4}");
    }

    [Fact]
    public void TextConditioning_OnTheRealEncoder()
    {
        string encoder = Require("qwen3-vl-8b-gguf", "Qwen3VL-8B-Instruct-Q8_0.gguf");
        string prompt = Environment.GetEnvironmentVariable("STINGRAY_QWENIMAGE21_PROMPT") ?? "a lovely cat";

        float[] embeds = QwenImage21TextConditioning.Encode(encoder, [], prompt)[0].Embeds;
        int tokens = embeds.Length / new QwenImage21Params().TextDim;

        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_COND_PATH", embeds);
        _output.WriteLine($"{tokens} tokens");
        Assert.Equal(tokens * 4096, embeds.Length);
        Report("text states", embeds);
    }

    [Fact]
    public void TransformerStep_OnTheRealFile()
    {
        string file = Require("qwen-image-2.1-turbo-gguf", "qwen-image-2.1-turbo-Q4_K_M.gguf");
        int h = Setting("STINGRAY_QWENIMAGE21_LATENT_HEIGHT", 16), w = Setting("STINGRAY_QWENIMAGE21_LATENT_WIDTH", 16);
        var latent = EulerFlowScheduler.SampleNoise(64 * h * w, 1);
        DiffusionParityHooks.TryLoadNoise("STINGRAY_QWENIMAGE21_INJECT_NOISE_PATH", latent);
        string? cond = Environment.GetEnvironmentVariable("STINGRAY_QWENIMAGE21_COND_PATH");
        float[] text = EulerFlowScheduler.SampleNoise(8 * 4096, 2);
        if (!string.IsNullOrEmpty(cond))
        {
            var bytes = File.ReadAllBytes(cond);
            text = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, text, 0, bytes.Length);
        }

        using var weights = GgufWeightLoader.Open(file);
        using var model = new QwenImage21Model(weights);
        var velocity = model.Forward(latent, h, w, 1f, model.ReadPrompt(text));

        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_VELOCITY_PATH", velocity);
        Report("velocity", velocity);
    }

    [Fact]
    public void Decoder_OnTheRealFile()
    {
        string file = Require("qwen-image-2.1-aux", "qwen_image_2.1_vae_bf16.safetensors");
        int h = Setting("STINGRAY_QWENIMAGE21_LATENT_HEIGHT", 16), w = Setting("STINGRAY_QWENIMAGE21_LATENT_WIDTH", 16);
        var latent = EulerFlowScheduler.SampleNoise(64 * h * w, 3);
        DiffusionParityHooks.TryLoadNoise("STINGRAY_QWENIMAGE21_VAE_LATENT_PATH", latent);

        using var weights = SafetensorsLoader.Open(file);
        var pixels = new QwenImage21VaeDecoder(weights).Decode(latent, h, w);

        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_PIXELS_PATH", pixels);
        Assert.Equal(4 * h * 16 * w * 16, pixels.Length);
        Report("pixels", pixels);
    }
}
