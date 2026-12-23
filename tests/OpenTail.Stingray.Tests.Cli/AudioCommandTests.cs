using OpenTail.Stingray.Cli;
using Xunit;

namespace OpenTail.Stingray.Tests.Cli;

public sealed class AudioCommandTests
{
    [Fact]
    public void RejectsMissingPromptAndModelBeforeLoading()
    {
        Assert.NotNull(new AudioCommand.Settings().Validate());
        Assert.NotNull(new AudioCommand.Settings { Prompt = "music" }.Validate());
    }

    [Fact]
    public void RequiresCompleteEncoderAndValidGenerationSettings()
    {
        using var folder = new TempAudioFolder();
        string model = Path.Combine(folder.Path, "audio.safetensors");
        File.WriteAllText(model, "");
        Assert.NotNull(new AudioCommand.Settings { Prompt = "music", Model = model, EncoderDirectory = folder.Path }.Validate());
        File.WriteAllText(Path.Combine(folder.Path, "model.safetensors"), "");
        File.WriteAllText(Path.Combine(folder.Path, "tokenizer.json"), "");
        Assert.Null(new AudioCommand.Settings { Prompt = "music", Model = model, EncoderDirectory = folder.Path }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, Duration = float.NaN }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, Steps = 0 }.Validate());
    }

    private sealed class TempAudioFolder : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("stingray-audio-").FullName;
        public void Dispose() => Directory.Delete(Path, recursive: true);
    }
}
