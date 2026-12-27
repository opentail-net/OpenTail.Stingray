using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.StableAudio;
using OpenTail.Stingray.Diffusion.Songs;

namespace OpenTail.Stingray.Cli;

/// <summary>Text-to-audio generation: sounds and music with Stable Audio 3 Small, songs with YuE2.</summary>
public sealed partial class AudioCommand : Command<AudioCommand.Settings>
{
    public sealed partial class Settings : CommandSettings
    {
        [CommandOption("-p|--prompt <TEXT>")]
        public string? Prompt { get; init; }

        [CommandOption("-m|--model <PATH>")]
        public string? Model { get; init; }

        [CommandOption("--encoder-dir <PATH>")]
        public string? EncoderDirectory { get; init; }

        [CommandOption("--text-encoder <PATH>")]
        [Description("ACE-Step Qwen3-Embedding GGUF (auto-found beside the model when available)")]
        public string? TextEncoderFile { get; init; }

        [CommandOption("--duration <SECONDS>")]
        [Description("Length of sound/music. Default 5 seconds; a song: max duration, default 120 seconds")]
        public float? Duration { get; init; }

        [CommandOption("--steps <N>")]
        [Description("Steps from noise to sound. Default 25; a song: 32 with YuE2, 15 with ACE-Music; ACE-Step Turbo is fixed at 8")]
        public int? Steps { get; init; }

        [CommandOption("--cfg-scale <VALUE>")]
        [Description("Stable Audio classifier-free guidance scale. Default 6; use 1 to disable guidance")]
        public float? CfgScale { get; init; }

        [CommandOption("--shift <VALUE>")]
        [Description("ACE-Step Turbo schedule shift: 1, 2, or 3 (default 1)")]
        public float? Shift { get; init; }

        [CommandOption("--sampler <NAME>")]
        [Description("Stable Audio sampler: euler (default) or pingpong (CPU only)")]
        public string? Sampler { get; init; }

        [CommandOption("--lyrics <TEXT>")]
        [Description("Lyrics (YuE2, ACE-Music, or ACE-Step Turbo); the prompt describes the style")]
        public string? Lyrics { get; init; }

        [CommandOption("--lyrics-file <PATH>")]
        [Description("A text file with the lyrics")]
        public string? LyricsFile { get; init; }

        [CommandOption("--score <KIND>")]
        [Description("What a song model writes before the music: full (melody and chords), melody or none. Default full")]
        public string? Score { get; init; }

        [CommandOption("--score-file <PATH>")]
        [Description("A score in ABC notation that the song follows, instead of one that the model writes")]
        public string? ScoreFile { get; init; }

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
            return "--model requires YuE2/ACE-Music, ACE-Step Turbo safetensors, Stable Audio 3, or compatible packed audio weights.";
            if (string.IsNullOrWhiteSpace(Output) || !Output.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
                return "--output must be a WAV file.";
            if (Steps is < 1 or > 100 || Seed < -1) return "Choose 1 to 100 steps and a seed of -1 or greater.";
            if (CfgScale is { } cfgScale && (!float.IsFinite(cfgScale) || cfgScale < 1f || cfgScale > 20f))
                return "--cfg-scale must be a finite value from 1 to 20.";
            if (Backend is not ("auto" or "cpu" or "vulkan")) return "--backend must be auto, cpu or vulkan.";
            if (Sampler is not (null or "euler" or "pingpong")) return "--sampler must be euler or pingpong.";
            if (Sampler == "pingpong" && Backend != "cpu") return "--sampler pingpong requires --backend cpu.";
            if (AceStepModelFiles.IsTurboCheckpoint(Model)) return ValidateAceStep();
            if (TextEncoderFile is not null || Shift is not null) return "--text-encoder and --shift are only for ACE-Step Turbo.";
            if (SongPipelines.IsSongModel(Model))
                return CfgScale is not null || Sampler is not null ? "--cfg-scale and --sampler are only for Stable Audio 3." : ValidateSong();
            if (Lyrics is not null || LyricsFile is not null || Score is not null || ScoreFile is not null)
                return "--lyrics and --score are for a song model (YuE2, ACE-Music).";
            if (string.IsNullOrWhiteSpace(EncoderDirectory) ||
                !File.Exists(Path.Combine(EncoderDirectory, "model.safetensors")) ||
                !File.Exists(Path.Combine(EncoderDirectory, "tokenizer.json")))
                return "--encoder-dir requires the T5Gemma weights and tokenizer.";
            if (Duration is { } seconds && !(seconds is >= 1 and <= 60)) return "--duration must be 1 to 60 seconds.";
            return null;
        }
    }

    protected override int Execute(Settings settings, CancellationToken cancellation)
    {
        cancellation.ThrowIfCancellationRequested();
        if (AceStepModelFiles.IsTurboCheckpoint(settings.Model!)) return GenerateAceStep(settings, cancellation);
        if (SongPipelines.IsSongModel(settings.Model!)) return Sing(settings, cancellation);
        // The process is dedicated to this request. StableAudioPipeline's resolver honors this
        // environment override when no explicit backend is passed.
        var oldBackend = Environment.GetEnvironmentVariable("STINGRAY_BACKEND");
        try
        {
            if (settings.Backend == "cpu") Environment.SetEnvironmentVariable("STINGRAY_BACKEND", "cpu");
            using var gpu = settings.Backend == "vulkan" ? new VulkanBackend() : null;
            using IWeightLoader weights = settings.Model!.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                ? PackedAudioWeights.Open(settings.Model, "model_weights/") : SafetensorsLoader.Open(settings.Model);
            using var encoder = SafetensorsLoader.OpenDirectory(settings.EncoderDirectory!);
            using var pipeline = new StableAudioPipeline(weights, encoder, settings.EncoderDirectory, backend: gpu);
            cancellation.ThrowIfCancellationRequested();
            pipeline.Generate(new StableAudioRequest
            {
                Prompt = settings.Prompt,
                DurationSeconds = settings.Duration ?? 5,
                Steps = settings.Steps ?? 25,
                CfgScale = settings.CfgScale ?? 6.0f,
                Sampler = settings.Sampler == "pingpong" ? StableAudioSampler.PingPong : StableAudioSampler.Euler,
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
}
