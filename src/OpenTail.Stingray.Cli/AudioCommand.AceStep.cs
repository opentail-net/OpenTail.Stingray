using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.AceStep;
using OpenTail.Stingray.Diffusion.AceStep.Conditioning;
using OpenTail.Stingray.Diffusion.AceStep.Text;
using OpenTail.Stingray.Diffusion.AceStep.Transformer;
using OpenTail.Stingray.Diffusion.AceStep.Vae;

namespace OpenTail.Stingray.Cli;

internal sealed record AceStepModelFiles(string TransformerPath, string VaePath, string TextEncoderPath)
{
    private const string TextEncoderName = "Qwen3-Embedding-0.6B-Q8_0.gguf";

    internal static bool IsTurboCheckpoint(string path)
    {
        string directory = Path.GetDirectoryName(path) ?? string.Empty;
        string name = Path.GetFileName(path);
        return name.Equals("turbo.safetensors", StringComparison.OrdinalIgnoreCase) &&
            directory.Contains("acestep", StringComparison.OrdinalIgnoreCase);
    }

    internal static bool TryResolve(string transformerPath, string? explicitTextEncoder, out AceStepModelFiles? files)
    {
        files = null;
        if (!IsTurboCheckpoint(transformerPath)) return false;

        string directory = Path.GetDirectoryName(transformerPath) ?? string.Empty;
        string? vaePath = new[]
        {
            Path.Combine(directory, "vae.safetensors"),
            Path.Combine(directory, "vae", "diffusion_pytorch_model.safetensors"),
            Path.Combine(directory, "vae", "ace_1.5_vae.safetensors"),
        }.FirstOrDefault(File.Exists);
        if (vaePath is null) return false;

        string? textEncoder = null;
        if (!string.IsNullOrWhiteSpace(explicitTextEncoder))
        {
            if (File.Exists(explicitTextEncoder)) textEncoder = Path.GetFullPath(explicitTextEncoder);
        }
        else
        {
            for (DirectoryInfo? current = new(directory); current is not null; current = current.Parent)
            {
                string[] candidates =
                [
                    Path.Combine(current.FullName, TextEncoderName),
                    Path.Combine(current.FullName, "embed", TextEncoderName),
                ];
                textEncoder = candidates.FirstOrDefault(File.Exists);
                if (textEncoder is not null) break;
            }
        }

        if (textEncoder is null) return false;
        files = new AceStepModelFiles(Path.GetFullPath(transformerPath), Path.GetFullPath(vaePath), Path.GetFullPath(textEncoder));
        return true;
    }
}

public sealed partial class AudioCommand
{
    public sealed partial class Settings
    {
        private string? ValidateAceStep()
        {
            if (EncoderDirectory is not null) return "--encoder-dir is not for ACE-Step; it uses a Qwen3-Embedding GGUF.";
            if (CfgScale is not null || Sampler is not null) return "--cfg-scale and --sampler are only for Stable Audio 3.";
            if (Score is not null || ScoreFile is not null) return "--score and --score-file are not supported by ACE-Step Turbo.";
            if (Lyrics is not null && LyricsFile is not null) return "Give --lyrics or --lyrics-file, not both.";
            if (LyricsFile is not null && !File.Exists(LyricsFile)) return $"Lyrics not found: {LyricsFile}";
            if (Steps is not (null or 8)) return "ACE-Step Turbo uses its fixed eight-step schedule.";
            if (Shift is { } shift && shift is not (1f or 2f or 3f)) return "ACE-Step --shift must be 1, 2, or 3.";
            if (Duration is { } seconds && !(seconds is >= 1 and <= 60)) return "ACE-Step duration must be 1 to 60 seconds.";
            if (TextEncoderFile is not null && !File.Exists(TextEncoderFile)) return $"ACE-Step text encoder not found: {TextEncoderFile}";
            return AceStepModelFiles.TryResolve(Model!, TextEncoderFile, out _)
                ? null
                : "ACE-Step Turbo needs its VAE weights and Qwen3-Embedding-0.6B-Q8_0.gguf. Add the files beside the transformer or pass --text-encoder.";
        }
    }

    private static int GenerateAceStep(Settings settings, CancellationToken cancellation)
    {
        string? oldBackend = Environment.GetEnvironmentVariable("STINGRAY_BACKEND");
        try
        {
            if (settings.Backend == "cpu") Environment.SetEnvironmentVariable("STINGRAY_BACKEND", "cpu");
            if (!AceStepModelFiles.TryResolve(settings.Model!, settings.TextEncoderFile, out var files) || files is null)
                throw new FileNotFoundException("ACE-Step package files could not be resolved after validation.");

            using var gpu = GpuFor(settings.Backend);
            using var turboLoader = SafetensorsLoader.Open(files.TransformerPath);
            using var vaeLoader = SafetensorsLoader.Open(files.VaePath);
            using var transformer = AceStepDiTWeights.Load(turboLoader);
            var condition = AceStepConditionEncoderWeights.Load(turboLoader);
            var timbre = AceStepTimbreEncoderWeights.Load(turboLoader);
            var vae = AceStepOobleckDecoderWeights.Load(vaeLoader);
            var vaeEncoder = AceStepOobleckEncoderWeights.Load(vaeLoader);
            using var textEncoder = new AceStepQwen3TextEncoder(files.TextEncoderPath);
            var model = new AceStepModel
            {
                Transformer = transformer,
                Vae = vae,
                VaeEncoder = vaeEncoder,
                TextEncoder = textEncoder,
                ConditionEncoder = condition,
                TimbreEncoder = timbre,
            };

            using var pipeline = new AceStepPipeline(model, gpu);
            cancellation.ThrowIfCancellationRequested();
            string lyrics = settings.LyricsFile is { } lyricsFile ? File.ReadAllText(lyricsFile) : settings.Lyrics ?? string.Empty;
            StereoAudioBuffer result = pipeline.Generate(new AceStepGenerationParams
            {
                Prompt = settings.Prompt!,
                Lyrics = lyrics,
                Instrumental = string.IsNullOrWhiteSpace(lyrics),
                DurationSeconds = settings.Duration ?? 5,
                Shift = settings.Shift ?? AceStepConfig.DefaultShift,
                Seed = settings.Seed < 0 ? null : settings.Seed,
            });

            var interleaved = new float[result.SampleCount * 2];
            for (int i = 0; i < result.SampleCount; i++)
            {
                interleaved[2 * i] = result.Left[i];
                interleaved[2 * i + 1] = result.Right[i];
            }
            WavWriter.WriteWav(settings.Output, interleaved, result.SampleRate, channels: 2, DitherMode.Tpdf);
            Console.WriteLine($"Audio saved: {Path.GetFullPath(settings.Output)} ({result.DurationSeconds:0.0} s)");
            return 0;
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ACE-Step generation failed: {ex.Message}");
            return 1;
        }
        finally
        {
            Environment.SetEnvironmentVariable("STINGRAY_BACKEND", oldBackend);
        }
    }
}
