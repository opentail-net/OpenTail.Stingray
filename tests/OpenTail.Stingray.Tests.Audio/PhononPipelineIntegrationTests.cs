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
    }
}
