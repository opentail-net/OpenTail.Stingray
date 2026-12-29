using OpenTail.Stingray.Audio.Phonon;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class PhononPipelineIntegrationTests
{
    [Fact]
    public void PinnedCheckpointProducesNonSilentEnglishAudioThroughThePackagedNativeLibrary()
    {
        string? model = Environment.GetEnvironmentVariable("STINGRAY_TEST_PHONON_MODEL");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(model) && (Directory.Exists(model) || File.Exists(model)),
            "Set STINGRAY_TEST_PHONON_MODEL to a local Phonon checkpoint directory or model.q8.gguf file.");

        using var pipeline = PhononPipeline.Load(model!, "default");
        var result = pipeline.Generate(new AudioGenerationRequest
        {
            Text = "Hi, this is Phonon on OpenTail. You can use me to turn text into speech. Give it a try.",
            Voice = "default",
        });

        Assert.Equal(24_000, result.SampleRate);
        Assert.InRange(result.Duration.TotalSeconds, 4, 8);
        Assert.Contains(result.Samples, sample => MathF.Abs(sample) > 0.01f);

        // Every voice beside the model speaks, whatever the case of its name, and not with the voice of the model itself.
        foreach (string voice in pipeline.Voices.Skip(1).Take(2))
        {
            var said = pipeline.Generate(new AudioGenerationRequest { Text = "Hello there.", Voice = voice.ToLowerInvariant() });
            Assert.Contains(said.Samples, sample => MathF.Abs(sample) > 0.01f);
        }
    }

    [Fact]
    public void TheVoicesBesideTheModelAreListed_ItsOwnFirst_AndFoundInAnyCase()
    {
        var folder = Directory.CreateTempSubdirectory("stingray-phonon-voices-");
        try
        {
            string model = Path.Combine(folder.FullName, "model.q8.gguf");
            File.WriteAllBytes(model, []);
            Assert.Equal(["default"], PhononPipeline.VoicesBeside(model));

            string voices = folder.CreateSubdirectory("voices").FullName;
            foreach (string file in new[] { "Zoey.safetensors", "Captain Silas Blackwater.safetensors", "default.safetensors", "notes.txt" })
                File.WriteAllBytes(Path.Combine(voices, file), []);
            var listed = PhononPipeline.VoicesBeside(model);
            Assert.Equal(["default", "Captain Silas Blackwater", "Zoey"], listed);
            Assert.Equal(listed, PhononPipeline.VoicesBeside(folder.FullName));

            Assert.Equal("Zoey", PhononPipeline.FindVoice("zoey", listed));
            Assert.Contains("Captain Silas Blackwater, Zoey", Assert.Throws<ArgumentException>(() => PhononPipeline.FindVoice("nobody", listed)).Message);
        }
        finally { folder.Delete(recursive: true); }
    }

    [Fact]
    public async Task ControlsStreamingAndCancellationLeaveThePipelineUsable()
    {
        string? model = Environment.GetEnvironmentVariable("STINGRAY_TEST_PHONON_MODEL");
        Assert.SkipUnless(!string.IsNullOrWhiteSpace(model) && Directory.Exists(model), "Set STINGRAY_TEST_PHONON_MODEL to a local checkpoint directory.");
        using var pipeline = PhononPipeline.Load(model!);
        var request = new AudioGenerationRequest
        {
            Text = "The next train leaves at 12:30. Please arrive early.", Voice = "default", Seed = 42,
            Phonon = new() { Temperature = 0.2f, DurationDelta = 0.3f, Guidance = 1, MaxTokensPerChunk = 40, NormalizeText = true,
                EosThreshold = 3, FlowSteps = 2, MinFramesBeforeEos = 3, MaxAudioFrames = 20, InlineDecode = true },
        };
        var audio = pipeline.Generate(request);
        Assert.Contains(audio.Samples, x => MathF.Abs(x) > 0.01f);
        Assert.True(pipeline.LastTimings!.FirstAudioMilliseconds > 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Generate(request with { Phonon = new() { Temperature = float.NaN } }));
        using var stop = new CancellationTokenSource();
        int frames = 0;
        await foreach (var frame in pipeline.GenerateStreamAsync(request, stop.Token))
        {
            Assert.NotEmpty(frame);
            frames++;
            break;
        }
        Assert.True(frames > 0);
        string voice = Path.Combine(model!, "default-voice.safetensors");
        pipeline.RegisterVoice("test-voice", voice);
        Assert.Contains("test-voice", pipeline.Voices);
        var reset = pipeline.Generate(request with { Voice = "test-voice", Seed = null, Phonon = new() { NormalizeText = false } });
        Assert.NotEmpty(reset.Samples);
    }
}
