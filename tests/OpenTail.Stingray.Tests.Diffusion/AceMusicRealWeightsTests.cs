using System.Diagnostics;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.AceMusicFlash;
using OpenTail.Stingray.Diffusion.Songs;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// ACE-Music V1 Flash with its real file, against the same weights in transformers 5.7's Qwen3.5 layers and a converter written in torch 2.11 with transposed
/// convolutions, all in 32 bits on the processor: a prompt with a plan and a short score, 41 frames of music and 10 frames of sound.
/// </summary>
public sealed class AceMusicRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private static readonly TorchGolden Reference = new("AceMusicTorchGolden");

    private static GgufModel OpenFile()
    {
        var path = AudioTestPaths.FindModelFile("ace-music-v1-flash-q8_0.gguf");
        Assert.SkipUnless(path is not null, "ace-music-v1-flash-q8_0.gguf is not on this PC");
        return GgufModel.Open(path!);
    }

    private static (string Text, int[] Words) Named(string name) => Reference.Json("words").GetProperty(name) is var pair ? (pair[0].GetString()!, TorchGolden.Whole(pair[1])) : default;

    [Fact]
    public void Words_AreTheReferences()
    {
        using var file = OpenFile();
        var words = new AceMusicWords(file);
        const string style = "slow blues, male voice, Hammond organ", lyrics = "[verse]\n  Rain on the café window, träume weiter\n";
        string plan = Named("plan").Text;
        Assert.Equal(Named("chat").Text, AceMusicWords.Chat(style, lyrics, withScore: true));
        foreach (string name in new[] { "chat", "plan", "score", "all" })
        {
            var (text, ids) = Named(name);
            Assert.Equal(ids, words.Encode(text));
            Assert.Equal(text, words.Decode(ids));
        }
        var entries = AceMusicWords.Entries(plan)!;
        Assert.Equal(Named("description").Text, AceMusicWords.Description(entries, style, 30));
        Assert.Equal(Named("description").Words, words.EncodeForSound(Named("description").Text));
        Assert.Equal(Named("lyrics").Text, AceMusicWords.Lyrics(entries, "[verse]\nRain on the café window, träume weiter"));
        Assert.Equal(Named("lyrics").Words, words.EncodeForSound(Named("lyrics").Text));
    }

    /// <summary>The best word each time, in music and in text; the second text begins like the first, so the model reads it anew.</summary>
    [Fact]
    public void LanguageModel_WritesTheReferencesWords()
    {
        using var file = OpenFile();
        using var weights = new PackedAudioWeights(file, "");
        using var model = new AceMusicLanguageModel(weights);
        var best = new WordSampling(0, 1, 1, 1, 1);
        var (all, chat) = (Named("all").Words, Named("chat").Words);
        var watch = Stopwatch.StartNew();
        double off = TorchGolden.Distance(TorchGolden.Every(16, model.Expected(all, AceMusicWords.MusicStart, AceMusicWords.Codes)), Reference.Values("lm_music"));
        output.WriteLine($"{all.Length} words read in {watch.Elapsed.TotalSeconds:F1} s, scores off by {off:F4}");
        watch.Restart();
        int[] music = TorchGolden.Whole(Reference.Json("words").GetProperty("music")), planned = TorchGolden.Whole(Reference.Json("words").GetProperty("planned"));
        var written = model.Write(all, best, AceMusicWords.MusicStart, AceMusicWords.Codes, music.Length, seed: 0);
        output.WriteLine($"{music.Length / watch.Elapsed.TotalSeconds:F1} words of music a second");
        Assert.Equal(music, written);
        watch.Restart();
        Assert.Equal(planned, model.Write(chat, best, 0, AceMusicWords.MusicStart, planned.Length, seed: 0));
        output.WriteLine($"{chat.Length} words read and {planned.Length} of text written in {watch.Elapsed.TotalSeconds:F1} s");
        Assert.InRange(off, 0, 0.01);
    }

    [Fact]
    public void SoundModel_FindsTheReferencesDirection()
    {
        using var file = OpenFile();
        using var weights = new PackedAudioWeights(file, "");
        using var model = new AceMusicSoundModel(weights);
        foreach (var (reader, words, name) in new[] { ("dit/prompt_encoder.", "description", "described"), ("dit/lyrics_encoder.", "lyrics", "sung") })
        {
            double off = TorchGolden.Distance(TorchGolden.Every(16, model.Read(reader, Named(words).Words, 2048)), Reference.Values(name));
            output.WriteLine($"{words}: off by {off:F5}");
            Assert.InRange(off, 0, 0.01);
        }
        var song = model.Prepare(Named("description").Words, Named("lyrics").Words, TorchGolden.Whole(Reference.Json("codes")));
        foreach (var (name, level) in new[] { ("velocity_100", 1f), ("velocity_040", 0.4f) })
        {
            var watch = Stopwatch.StartNew();
            double off = TorchGolden.Distance(model.Forward(Reference.Values("noise"), level, song), Reference.Values(name));
            output.WriteLine($"level {level}: off by {off:F5}, {watch.Elapsed.TotalSeconds:F2} s");
            Assert.InRange(off, 0, 0.01);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Decoder_MakesTheReferencesSound(bool onTheChip)
    {
        using var file = OpenFile();
        using var weights = new PackedAudioWeights(file, "");
        using var device = onTheChip ? new VulkanBackend() : null;
        using var decoder = new AceMusicDecoder(weights, device);
        Assert.Equal(onTheChip, decoder.RunsOnDevice);
        float[] frames = Reference.Values("frames"), sound = Reference.Values("sound");
        for (int run = 0; run < 2; run++)   // the first one also reads the weights
        {
            var watch = Stopwatch.StartNew();
            double off = TorchGolden.Distance(decoder.Decode(frames), sound);
            output.WriteLine($"off by {off:E2}, {watch.Elapsed.TotalSeconds:F1} s for 0.4 s of sound");
            Assert.InRange(off, 0, 1e-3);
        }
    }
}
