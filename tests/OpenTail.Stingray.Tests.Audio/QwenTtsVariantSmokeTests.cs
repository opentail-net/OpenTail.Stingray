using System.Diagnostics;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsVariantSmokeTests
{
    [Theory]
    [InlineData("STINGRAY_TEST_QWEN_TTS_17B", "customvoice", "Serena", null)]
    [InlineData("STINGRAY_TEST_QWEN_TTS_DESIGN", "voicedesign", null, "A calm, warm voice speaking clearly.")]
    [InlineData("STINGRAY_TEST_QWEN_TTS_BASE", "base", null, null)]
    public void GeneratesRealVariant(string modelVariable, string name, string? speaker, string? instruction)
    {
        string? model = Environment.GetEnvironmentVariable(modelVariable);
        string? codec = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_CODEC");
        Assert.SkipUnless(model is not null && File.Exists(model) && codec is not null && File.Exists(codec),
            "Set the model and codec environment variables to run the real Qwen TTS smoke.");
        var watch = Stopwatch.StartNew();
        using var pipeline = QwenTtsPipeline.Load(model!, codec!);
        double loadSeconds = watch.Elapsed.TotalSeconds;
        watch.Restart();
        var wav = pipeline.Generate("Hello, this is OpenTail. You can use me to turn text into speech.",
            maxFrames: 60, seed: 42, instruction: instruction, speaker: speaker);
        double generationSeconds = watch.Elapsed.TotalSeconds;
        Assert.NotEmpty(wav);
        Assert.All(wav, sample => Assert.True(float.IsFinite(sample)));
        Assert.Contains(wav, sample => Math.Abs(sample) > 1e-6f);
        Console.WriteLine($"{name}: load={loadSeconds:F2}s generation={generationSeconds:F2}s audio={wav.Length / 24000.0:F2}s seed=42 maxFrames=60");
        string? output = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_OUTPUT");
        if (output is not null)
        {
            Directory.CreateDirectory(output);
            new AudioGenerationResult(wav, 24000).SaveWav(Path.Combine(output, $"qwen-tts-{name}.wav"));
        }
    }
    [Fact]
    public async Task StreamsRealWideTalker()
    {
        string? model = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_17B");
        string? codec = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_CODEC");
        Assert.SkipUnless(model is not null && File.Exists(model) && codec is not null && File.Exists(codec),
            "Set the 1.7B model and codec paths to run streaming verification.");
        using var pipeline = QwenTtsPipeline.Load(model!, codec!);
        int samples = 0;
        await foreach (var chunk in pipeline.GenerateStreamAsync("Hello there.", chunkFrames: 2, maxFrames: 3, speaker: "Serena"))
        {
            Assert.All(chunk, sample => Assert.True(float.IsFinite(sample)));
            samples += chunk.Length;
        }
        Assert.True(samples > 0);
    }

    [Theory]
    [InlineData("STINGRAY_TEST_QWEN_TTS_BASE", null)]
    [InlineData("STINGRAY_TEST_QWEN_TTS_17B", "Serena")]
    public async Task StreamingAndOfflineMatchForTheSameSeed(string modelVariable, string? speaker)
    {
        string? model = Environment.GetEnvironmentVariable(modelVariable);
        string? codec = Environment.GetEnvironmentVariable("STINGRAY_TEST_QWEN_TTS_CODEC");
        Assert.SkipUnless(model is not null && File.Exists(model) && codec is not null && File.Exists(codec),
            "Set the talker and codec paths to run seeded streaming parity.");

        const string prompt = "Hello, this is OpenTail. You can use me to turn text into speech.";
        const int maxFrames = 7;
        const int seed = 42;
        using var pipeline = QwenTtsPipeline.Load(model!, codec!);
        var offline = pipeline.Generate(prompt, maxFrames: maxFrames, seed: seed, speaker: speaker);
        Assert.Equal(maxFrames * 1920, offline.Length);

        var chunks = new List<float[]>();
        await foreach (var chunk in pipeline.GenerateStreamAsync(prompt, chunkFrames: maxFrames + 1,
            maxFrames: maxFrames, seed: seed, speaker: speaker, ct: TestContext.Current.CancellationToken))
            chunks.Add(chunk);

        // One chunk gives the codec the same full frame history as offline decoding.
        var streamed = Assert.Single(chunks);
        Assert.True(MemoryMarshal.AsBytes(offline.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(streamed.AsSpan())),
            "The same seed and codec history must produce identical PCM.");
    }
}
