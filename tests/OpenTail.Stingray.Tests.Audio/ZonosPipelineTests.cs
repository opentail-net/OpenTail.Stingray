using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Text;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.Zonos;
using OpenTail.Stingray.Core;
using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// ZONOS3 Mini on the released files. The fixture holds what audio.cpp (<c>4b3ff2cc</c>) made of two sentences in ready voices: the rows it drew, its likeliest code after each row, and the
/// codes and half a second of the sound of the first. They were drawn, as in use: without sampling the model only repeats its code for silence, and a match on that proves nothing.
/// </summary>
public sealed class ZonosPipelineTests : HeavyTestBase
{
    private static string Files()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/tts/zonos3-mini/gguf/backbone-ptq.gguf");
        Assert.SkipUnless(path is not null, "backbone-ptq.gguf of ZONOS3 Mini is not on this PC");
        return Path.GetDirectoryName(path!)!;
    }

    /// <summary>The fixture's lists, each a length and 16-bit numbers.</summary>
    private static List<int[]> Reference()
    {
        ReadOnlySpan<byte> data = File.ReadAllBytes(AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Audio/Fixtures/zonos3-audiocpp.bin")!);
        var lists = new List<int[]>();
        while (data.Length > 0)
        {
            int count = MemoryMarshal.Read<int>(data);
            int[] list = new int[count];
            for (int i = 0; i < count; i++) list[i] = MemoryMarshal.Read<short>(data[(4 + 2 * i)..]);
            lists.Add(list);
            data = data[(4 + 2 * count)..];
        }
        return lists;
    }

    [Theory]
    [InlineData(0, "The meeting starts at nine tomorrow morning. Please bring your notes!", "voices/English/Savannah_en-American_F_1.embedding.npy")]
    [InlineData(2, "A cold wind moved over the water, and the old men stood by the wall.", "voices/English/Willow_en-asrm_F_1.embedding.npy")]
    public void TheNetwork_LikesTheSameCodesAsTheReference(int first, string text, string voice)
    {
        string folder = Files();
        var reference = Reference();
        int[] rows = reference[first], best = reference[first + 1];
        using var file = GgufModel.Open(Path.Combine(folder, "backbone-ptq.gguf"));
        var weights = new ZonosWeights(file);
        var tokenizer = GgufTokenizer.FromSource(HuggingFaceTokenizerSource.FromJson(Encoding.UTF8.GetBytes(file.GetMetadata("zonos3.tokenizer.json", ""))).Source!);
        var prompt = ZonosPrompt.Build(weights, tokenizer.Encode(text), NumpyFile.ReadFloats(Path.Combine(folder, voice), SpeakerDim));

        const int width = Codebooks + 1;
        var network = new ZonosBackbone(weights, prompt.Rows + rows.Length / width);
        float[] scores = network.Read(prompt.Ids, prompt.Replaced);
        int same = 0;
        for (int at = 0; ; at += width)
        {
            for (int c = 0; c < Codebooks; c++)
                if (TensorPrimitives.IndexOfMax(scores.AsSpan(c * AudioVocab, CodebookSize)) == best[at / width * Codebooks + c]) same++;
            if (at == rows.Length) break;
            scores = network.Read(rows.AsSpan(at, width));
        }
        TestContext.Current.TestOutputHelper?.WriteLine($"{same} of {best.Length}");
        Assert.InRange(same, best.Length * 9 / 10, best.Length);
    }

    [Fact]
    public void TheDecoder_MakesTheSameSound()
    {
        var reference = Reference();
        using var file = GgufModel.Open(Path.Combine(Files(), "zac-keep2.gguf"));
        float[] sound = new ZonosDecoder(file).Decode(reference[4]);
        double noise = 0, signal = 0;
        for (int i = 0; i < reference[5].Length; i++)
        {
            double theirs = reference[5][i] / 32767.0, off = sound[30000 + i] - theirs;
            (noise, signal) = (noise + off * off, signal + theirs * theirs);
        }
        double match = 10 * Math.Log10(signal / noise);
        TestContext.Current.TestOutputHelper?.WriteLine($"{match:F1} dB");
        Assert.True(match > 40, $"{match:F1} dB");
    }

    [Fact]
    public async Task Speaks_InAReadyVoice_InItsOwn_AndInTheVoiceOfAClip()
    {
        using var pipeline = ZonosPipeline.Load(Files());
        string clip = Path.Combine(Path.GetTempPath(), $"zonos-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "The boats are coming home before the storm.", Seed = 1, Voice = "Rupert", OutputPath = clip };
            float[] rupert = pipeline.Generate(request).Samples;
            AssertSpeech(rupert, 1.5, 6);
            float[] copied = pipeline.Generate(request with { ReferenceAudioPath = clip, OutputPath = null }).Samples, usual = pipeline.Generate(request with { Voice = "Savannah", OutputPath = null }).Samples;
            AssertSpeech(copied, 1.5, 6);
            using var file = GgufModel.Open(Path.Combine(Files(), "spk-encoder.gguf"));
            var listener = new ZonosSpeakerEncoder(file);
            float Alike(float[] sound) => TensorPrimitives.CosineSimilarity(listener.Embed(rupert, pipeline.DefaultSampleRate), listener.Embed(sound, pipeline.DefaultSampleRate));
            Assert.True(Alike(copied) > Alike(usual) + 0.3f, $"copied {Alike(copied):F2}, another voice {Alike(usual):F2}");

            var two = request with { Text = "The boats are home. The storm is here.", Voice = "random", OutputPath = null };
            var parts = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(two, TestContext.Current.CancellationToken)) parts.Add(samples);
            Assert.Equal(2, parts.Count);
            Assert.All(parts, part => AssertSpeech(part, 0.5, 5));
            Assert.Empty(pipeline.Generate(two with { Text = " \n " }).Samples);
            Assert.Throws<ArgumentException>(() => pipeline.Generate(two with { Voice = "Nobody" }));
        }
        finally { File.Delete(clip); }
    }

    private static void AssertSpeech(float[] samples, double least, double most)
    {
        Assert.InRange(samples.Length / (double)ZonosDecoder.SampleRate, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.01, 0.5);
    }
}
