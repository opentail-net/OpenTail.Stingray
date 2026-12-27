using OpenTail.Stingray.Cli;
using OpenTail.Stingray.Diffusion;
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
        string packed = Path.Combine(folder.Path, "audio.gguf");
        File.WriteAllText(packed, "");
        Assert.Null(new AudioCommand.Settings { Prompt = "sound", Model = packed, EncoderDirectory = folder.Path }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, Duration = float.NaN }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, Steps = 0 }.Validate());
        Assert.Null(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, CfgScale = 1f }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, CfgScale = float.NaN }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, CfgScale = 0.5f }.Validate());
        Assert.NotNull(new AudioCommand.Settings
            { Prompt = "music", Model = model, EncoderDirectory = folder.Path, CfgScale = 20.1f }.Validate());
    }

    [Fact]
    public void AceStepTurboResolvesItsVaeAndQwenEncoderWithoutT5Gemma()
    {
        using var folder = new TempAudioFolder();
        string modelDir = Path.Combine(folder.Path, "acestep-v15");
        string embedDir = Path.Combine(folder.Path, "embed");
        Directory.CreateDirectory(modelDir);
        Directory.CreateDirectory(embedDir);
        string model = Path.Combine(modelDir, "turbo.safetensors");
        File.WriteAllText(model, "");
        File.WriteAllText(Path.Combine(modelDir, "vae.safetensors"), "");
        File.WriteAllText(Path.Combine(embedDir, "Qwen3-Embedding-0.6B-Q8_0.gguf"), "");

        Assert.Null(new AudioCommand.Settings { Prompt = "warm instrumental", Model = model }.Validate());
        Assert.Null(new AudioCommand.Settings { Prompt = "warm instrumental", Model = model, Shift = 2f, Steps = 8 }.Validate());
        Assert.NotNull(new AudioCommand.Settings { Prompt = "warm instrumental", Model = model, Steps = 4 }.Validate());
        Assert.NotNull(new AudioCommand.Settings { Prompt = "warm instrumental", Model = model, Shift = 4f }.Validate());
        Assert.NotNull(new AudioCommand.Settings { Prompt = "warm instrumental", Model = model, EncoderDirectory = folder.Path }.Validate());
    }

    [Fact]
    public void PackedWeightsResolveTheNativeNameAndMatrixShape()
    {
        using var folder = new TempAudioFolder();
        string path = Path.Combine(folder.Path, "tiny.gguf");
        const string name = "model.model.to_cond_embed.0.weight";
        using (var writer = new BinaryWriter(File.Create(path)))
        {
            void Str(string text)
            {
                var bytes = System.Text.Encoding.UTF8.GetBytes(text);
                writer.Write((ulong)bytes.Length);
                writer.Write(bytes);
            }
            writer.Write(0x46554747u); writer.Write(3u); writer.Write(1ul); writer.Write(1ul);
            Str("audiocpp.tensor_names"); writer.Write(9u); writer.Write(8u); writer.Write(1ul);
            Str("model_weights/" + name);
            Str("_audiocpp.0"); writer.Write(2u); writer.Write(2ul); writer.Write(2ul); writer.Write(0u); writer.Write(0ul);
            while (writer.BaseStream.Position % 32 != 0) writer.Write((byte)0);
            foreach (float value in new[] { 1f, 2f, 3f, 4f }) writer.Write(value);
        }

        using var weights = PackedAudioWeights.Open(path, "model_weights/");
        Assert.True(weights.Contains(name));
        Assert.False(weights.Contains("unknown"));
        Assert.Equal(new[] { 1f, 2f, 3f, 4f }, weights.ReadF32(name));
        Assert.True(weights.TryGetRaw(name, out var pointer, out var bytes, out var dtype, out var rows, out var columns));
        Assert.NotEqual(0, pointer);
        Assert.Equal(16, bytes);
        Assert.Equal(2, rows);
        Assert.Equal(2, columns);
    }

    private sealed class TempAudioFolder : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("stingray-audio-").FullName;
        public void Dispose() => Directory.Delete(Path, recursive: true);
    }
}
