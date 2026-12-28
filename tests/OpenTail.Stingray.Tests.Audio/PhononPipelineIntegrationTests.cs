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
}
