using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.VoxCpm2;

namespace OpenTail.Stingray.Tests.Audio.VoxCpm2;

/// <summary>What the pipeline adds around the model: the voice description and the order of the numbers.</summary>
public sealed class VoxCpm2PipelineTests
{
    [Theory]
    [InlineData(null, "")]
    [InlineData("  ", "")]
    [InlineData("a young woman, gentle voice", "(a young woman, gentle voice)")]
    [InlineData("(slightly faster, cheerful tone)", "(slightly faster, cheerful tone)")]
    public void ADescription_StandsInBracketsBeforeTheText(string? instructions, string expected) =>
        Assert.Equal(expected, VoxCpm2Pipeline.Description(instructions));

    [Fact]
    public void Patches_AreFourFramesOfAllChannels_AndTurnBack()
    {
        float[] channels = [.. Enumerable.Range(0, 3 * 8).Select(i => (float)i)]; // 3 channels of 8 frames

        var patches = VoxCpm2Pipeline.ToPatches(channels, 3);

        Assert.Equal(2, patches.Length);
        Assert.Equal([4f, 12f, 20f], patches[1][0]); // frame 4 of each channel
        Assert.Equal(channels, VoxCpm2Pipeline.ToChannels(patches, 3));
    }

    /// <summary>The first VoxCPM's file names its weights in another way; the same readers find them.</summary>
    [Theory]
    [InlineData("token_embd.weight", "weights/base_lm.embed_tokens.weight")]
    [InlineData("output_norm.weight", "weights/base_lm.norm.weight")]
    [InlineData("blk.12.attn_output.weight", "weights/base_lm.layers.12.self_attn.o_proj.weight")]
    [InlineData("residual_lm.blk.3.ffn_norm.weight", "weights/residual_lm.layers.3.post_attention_layernorm.weight")]
    [InlineData("locenc.special_token", "weights/feat_encoder.special_token")]
    [InlineData("locenc.blk.0.attn_q.weight", "weights/feat_encoder.encoder.layers.0.self_attn.q_proj.weight")]
    [InlineData("locdit.time_mlp.linear_1.bias", "weights/feat_decoder.estimator.time_mlp.linear_1.bias")]
    [InlineData("locdit.output_norm.weight", "weights/feat_decoder.estimator.decoder.norm.weight")]
    [InlineData("proj.res_to_dit.bias", "weights/res_to_dit_proj.bias")]
    [InlineData("stop.stop_head.weight", "weights/stop_head.weight")]
    [InlineData("audio_vae.encoder.fc_mu.weight", "audiovae_weights/encoder.fc_mu.weight")]
    public void TheFirstModelsNames_AreTurnedIntoVoxCpm2s(string name, string expected) => Assert.Equal(expected, VoxCpm2Config.NameAsInVoxCpm2(name));

    [Fact]
    public void AClip_LosesTheSilenceAroundIt_ButKeepsATenthOfASecond()
    {
        float[] clip = [.. new float[16000], .. Enumerable.Range(0, 16000).Select(i => 0.5f * MathF.Sin(i * 0.2f)), .. new float[16000]];

        float[] cut = VoxCpm2Pipeline.WithoutSilence(clip);

        Assert.InRange(cut.Length, 16000 + 2 * 1600, 16000 + 2 * (1600 + 2048));
        Assert.All(cut.Take(1600), v => Assert.Equal(0, v));
        Assert.Equal(clip.Max(), cut.Max());
        Assert.Equal(16000, VoxCpm2Pipeline.WithoutSilence(new float[16000]).Length); // nothing but silence stays as it is
    }
}

/// <summary>The whole pipeline on the released checkpoint: plain, by sentences, and copying a voice.</summary>
public sealed class VoxCpm2PipelineRealWeightsTests : HeavyTestBase
{
    [Fact]
    public async Task SpeaksWhole_BySentences_AndInTheVoiceOfAClip()
    {
        string? path = AudioTestPaths.FindRepoOrModel("models/_models/voxcpm2/VoxCPM2-GGUF/voxcpm2-q8_0.gguf");
        Assert.SkipUnless(path is not null, "voxcpm2-q8_0.gguf is not on this PC");
        using var pipeline = VoxCpm2Pipeline.Load(path!);
        string clip = Path.Combine(Path.GetTempPath(), $"voxcpm2-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "The tide is turning.", Instructions = "an old man, deep slow voice", OutputPath = clip };
            var first = pipeline.Generate(request);
            Assert.Equal(48000, first.SampleRate);
            AssertSpeech(first.Samples, 0.8, 6);
            Assert.Equal(first.Samples, pipeline.Generate(request).Samples); // a seed gives the same sound, also after another request

            var sentences = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(new AudioGenerationRequest { Text = "The boats are home. It is quiet now." }, TestContext.Current.CancellationToken))
                sentences.Add(samples);
            Assert.Equal(2, sentences.Count);
            Assert.All(sentences, s => AssertSpeech(s, 0.5, 6));

            AssertSpeech(pipeline.Generate(new AudioGenerationRequest { Text = "Good night.", ReferenceAudioPath = clip, ReferenceText = "The tide is turning." }).Samples, 0.4, 4);
        }
        finally { File.Delete(clip); }
    }

    /// <summary>The first VoxCPM, from its own file with the same engine: 16 kHz, a clip only together with its words, no description.</summary>
    [Fact]
    public async Task TheFirstModel_SpeaksWhole_BySentences_AndInTheVoiceOfAClip()
    {
        string? path = AudioTestPaths.FindModelFile("voxcpm-0.5b-q8_0-audiovae-f16.gguf");
        Assert.SkipUnless(path is not null, "voxcpm-0.5b-q8_0-audiovae-f16.gguf is not on this PC");
        using var pipeline = VoxCpm2Pipeline.Load(path!);
        Assert.Equal(("VoxCPM", 16000), (pipeline.Architecture, pipeline.DefaultSampleRate));
        string clip = Path.Combine(Path.GetTempPath(), $"voxcpm-{Guid.NewGuid():N}.wav");
        try
        {
            var request = new AudioGenerationRequest { Text = "Good morning, how are you?", OutputPath = clip, Seed = 4 };
            float[] first = pipeline.Generate(request).Samples;
            AssertSpeech(first, 0.8, 4, 16000);
            Assert.Equal(first, pipeline.Generate(request).Samples);

            var sentences = new List<float[]>();
            await foreach (float[] samples in pipeline.GenerateStreamAsync(new AudioGenerationRequest { Text = "The boats are home and the nets are dry. It is quiet on the water now." }, TestContext.Current.CancellationToken))
                sentences.Add(samples);
            Assert.Equal(2, sentences.Count);
            Assert.All(sentences, s => AssertSpeech(s, 0.8, 8, 16000));

            AssertSpeech(pipeline.Generate(new AudioGenerationRequest { Text = "Please bring your notes tomorrow.", ReferenceAudioPath = clip, ReferenceText = request.Text }).Samples, 0.8, 6, 16000);
            Assert.Throws<ArgumentException>(() => pipeline.Generate(new AudioGenerationRequest { Text = "Good night.", ReferenceAudioPath = clip }));
            Assert.Throws<ArgumentException>(() => pipeline.Generate(new AudioGenerationRequest { Text = "Good night.", Instructions = "an old man" }));
        }
        finally { File.Delete(clip); }
    }

    private static void AssertSpeech(float[] samples, double least, double most, double rate = 48000)
    {
        Assert.InRange(samples.Length / rate, least, most);
        Assert.InRange(Math.Sqrt(samples.Average(s => (double)s * s)), 0.005, 0.5);
    }
}
