using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Diffusion.StableAudio;

namespace OpenTail.Stingray.Cli;

/// <summary>Text-to-audio generation with the native Stable Audio 3 Small pipeline.</summary>
public sealed class AudioCommand : Command<AudioCommand.Settings>
{
    public sealed class Settings : CommandSettings
    {
        [CommandOption("-p|--prompt <TEXT>")]
        public string? Prompt { get; init; }

        [CommandOption("-m|--model <PATH>")]
        public string? Model { get; init; }

        [CommandOption("--encoder-dir <PATH>")]
        public string? EncoderDirectory { get; init; }

        [CommandOption("--duration <SECONDS>")]
        [DefaultValue(5f)]
        public float Duration { get; init; } = 5;

        [CommandOption("--steps <N>")]
        [DefaultValue(25)]
        public int Steps { get; init; } = 25;

        [CommandOption("--seed <N>")]
        [DefaultValue(-1)]
        public int Seed { get; init; } = -1;

        [CommandOption("--backend <NAME>")]
        [DefaultValue("auto")]
        public string Backend { get; init; } = "auto";

        [CommandOption("-o|--output <PATH>")]
        [DefaultValue("audio.wav")]
        public string Output { get; init; } = "audio.wav";

        public override string? Validate()
        {
            if (string.IsNullOrWhiteSpace(Prompt)) return "An audio prompt is required.";
            if (string.IsNullOrWhiteSpace(Model) || !File.Exists(Model) ||
                !(Model.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || Model.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)))
                return "--model requires Stable Audio 3 Small safetensors or audio.cpp-packed GGUF.";
            if (string.IsNullOrWhiteSpace(EncoderDirectory) ||
                !File.Exists(Path.Combine(EncoderDirectory, "model.safetensors")) ||
                !File.Exists(Path.Combine(EncoderDirectory, "tokenizer.json")))
                return "--encoder-dir requires the T5Gemma weights and tokenizer.";
            if (!float.IsFinite(Duration) || Duration is < 1 or > 60) return "--duration must be 1 to 60 seconds.";
            if (Steps is < 1 or > 100 || Seed < -1) return "Choose 1 to 100 steps and a seed of -1 or greater.";
            if (Backend is not ("auto" or "cpu" or "vulkan")) return "--backend must be auto, cpu or vulkan.";
            if (string.IsNullOrWhiteSpace(Output) || !Output.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
                return "--output must be a WAV file.";
            return null;
        }
    }

    protected override int Execute(Settings settings, CancellationToken cancellation)
    {
        cancellation.ThrowIfCancellationRequested();
        // The process is dedicated to this request. StableAudioPipeline's resolver honors this
        // environment override when no explicit backend is passed.
        var oldBackend = Environment.GetEnvironmentVariable("STINGRAY_BACKEND");
        try
        {
            if (settings.Backend == "cpu") Environment.SetEnvironmentVariable("STINGRAY_BACKEND", "cpu");
            using var gpu = settings.Backend == "vulkan" ? new VulkanBackend() : null;
            using IWeightLoader weights = settings.Model!.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                ? PackedAudioWeights.Open(settings.Model) : SafetensorsLoader.Open(settings.Model);
            using var encoder = SafetensorsLoader.OpenDirectory(settings.EncoderDirectory!);
            using var pipeline = new StableAudioPipeline(weights, encoder, settings.EncoderDirectory, backend: gpu);
            cancellation.ThrowIfCancellationRequested();
            pipeline.Generate(new StableAudioRequest
            {
                Prompt = settings.Prompt,
                DurationSeconds = settings.Duration,
                Steps = settings.Steps,
                Seed = settings.Seed,
                OutputPath = settings.Output,
                Progress = (step, total) =>
                {
                    cancellation.ThrowIfCancellationRequested();
                    Console.Error.WriteLine($"[Stable Audio] step {step}/{total}");
                },
            });
            Console.WriteLine($"Audio saved: {Path.GetFullPath(settings.Output)}");
            return 0;
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Audio generation failed: {ex.Message}");
            return 1;
        }
        finally { Environment.SetEnvironmentVariable("STINGRAY_BACKEND", oldBackend); }
    }

    /// <summary>Audio.cpp packs the native diffusion tensor names into a metadata array.</summary>
    internal sealed class PackedAudioWeights(GgufModel model, AudioCppPackedTensorSource source) : IWeightLoader
    {
        private const string Prefix = "model_weights/";
        private bool _disposed;

        public static PackedAudioWeights Open(string path)
        {
            var model = GgufModel.Open(path);
            try { return new PackedAudioWeights(model, new AudioCppPackedTensorSource(model)); }
            catch { model.Dispose(); throw; }
        }

        public bool Contains(string name) => source.HasTensor(Prefix + name);
        public float[] ReadF32(string name) => source.GetTensor(Prefix + name);

        public unsafe bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            string packedName = Prefix + name;
            if (!source.HasTensor(packedName) || source.GetRawInfo(packedName).NDimensions < 2)
            {
                dataPtr = 0; byteLen = 0; dtype = default; rows = 0; cols = 0;
                return false;
            }

            var info = source.GetRawInfo(packedName);
            dataPtr = (nint)source.GetRawDataPtr(packedName);
            byteLen = info.ByteSize;
            dtype = info.DType;
            rows = (int)info.Dimensions[1];
            cols = (int)info.Dimensions[0];
            return true;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            model.Dispose();
        }
    }
}
