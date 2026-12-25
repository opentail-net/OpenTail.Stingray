using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.AceStep.Vae;
using OpenTail.Stingray.Diffusion.Songs;
using OpenTail.Stingray.Diffusion.YuE2;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// YuE2 3B with its real file, against the same weights in transformers 5.7's Qwen3 (language model and sound model) and a converter written in plain torch 2.11,
/// all in 32 bits on the processor: a prompt with style, lyrics and a short score, 24 words of music and 24 frames of sound.
/// </summary>
public sealed class YuE2RealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private static SafetensorsLoader OpenFile()
    {
        var path = AudioTestPaths.FindModelFile("yue2_3b_bf16.safetensors");
        Assert.SkipUnless(path is not null, "yue2_3b_bf16.safetensors is not on this PC");
        return SafetensorsLoader.Open(path!);
    }

    private static readonly TorchGolden Reference = new("YuE2TorchGolden");

    private static float[] Golden(string name) => Reference.Values(name);

    private static int[] Words(string name) => TorchGolden.Whole(Reference.Json("words").GetProperty(name));

    [Fact]
    public void Words_AreTheReferences()
    {
        using var file = OpenFile();
        var tokens = YuE2Tokens.Read(file);
        var words = Reference.Json("words");
        string style = words.GetProperty("style").GetString()!, lyrics = words.GetProperty("lyrics").GetString()!, score = words.GetProperty("abc_text").GetString()!;
        foreach (var (name, kind) in new[] { ("none", SongScore.None), ("melody", SongScore.Melody), ("full", SongScore.Full) })
            Assert.Equal([YuE2Tokens.Start, .. Words(name), YuE2Tokens.ScoreStart], tokens.Prompt(style, lyrics, kind));
        Assert.Equal(Words("abc"), tokens.Encode(score));
        Assert.Equal(score, tokens.Decode(Words("abc")));
    }

    /// <summary>The scores after the prompt, 24 words written by always taking the best one, and the scores after them.</summary>
    [Theory]
    [InlineData(false, 0.01)]
    [InlineData(true, 0.05)]
    public void LanguageModel_WritesTheReferencesWords(bool compact, double tolerance)
    {
        using var file = OpenFile();
        var watch = Stopwatch.StartNew();
        using var model = new YuE2LanguageModel(file, words: 1024, compact);
        output.WriteLine($"loaded in {watch.Elapsed.TotalSeconds:F1} s");
        int[] prefix = Words("prefix");
        model.Read(prefix, out float[] scores);
        double text = TorchGolden.Distance(TorchGolden.Every(512, scores[..YuE2Tokens.TextWords]), Golden("scores_text"));

        watch.Restart();
        var written = model.WriteMusic(scores, new WordSampling(0, 1, 1, 1, 1, int.MaxValue), 24, seed: 0, out float[] last);
        output.WriteLine($"{24 / watch.Elapsed.TotalSeconds:F1} words a second; scores off by {text:F4} after the prompt");
        Assert.Equal(Words("greedy"), written);
        double music = TorchGolden.Distance(TorchGolden.Every(16, last), Golden("scores_music"));
        output.WriteLine($"and by {music:F4} after the music");
        Assert.InRange(Math.Max(text, music), 0, tolerance);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SoundModel_FindsTheReferencesDirection(bool onTheChip)
    {
        using var file = OpenFile();
        using var device = onTheChip ? new VulkanBackend() : null;
        using var model = new YuE2SoundModel(file, device);
        Assert.Equal(onTheChip, model.RunsOnDevice);
        const int frames = 24;
        int[] words = [.. Words("prefix"), .. Words("greedy"), YuE2Tokens.MusicEnd];
        var watch = Stopwatch.StartNew();
        var memory = model.Remember(words, frames);
        output.WriteLine($"{words.Length} words read in {watch.Elapsed.TotalSeconds:F1} s");
        var latent = Golden("latent");
        foreach (var (name, level) in new[] { ("velocity_100", 1f), ("velocity_035", 0.35f) })
        {
            watch.Restart();
            double off = TorchGolden.Distance(model.Forward(latent, frames, level, memory), Golden(name));
            output.WriteLine($"level {level}: off by {off:F5}, {watch.Elapsed.TotalSeconds:F2} s");
            Assert.InRange(off, 0, 0.01);
        }
    }

    [Fact]
    public void Converter_MakesTheReferencesSound()
    {
        using var file = OpenFile();
        var weights = AceStepOobleckDecoderWeights.LoadNumbered(file, "vae.decoder.");
        Assert.Equal((64, 1920), (weights.LatentChannels, weights.SamplesPerFrame));
        const int frames = 8;
        float[] latent = Golden("latent"), part = new float[64 * frames];
        for (int c = 0; c < 64; c++) latent.AsSpan(c * 24, frames).CopyTo(part.AsSpan(c * frames));
        double off = TorchGolden.Distance(AceStepOobleckDecoder.Decode(weights, part, frames), Golden("sound"));
        output.WriteLine($"off by {off:E2}");
        Assert.InRange(off, 0, 1e-3);
    }
}
