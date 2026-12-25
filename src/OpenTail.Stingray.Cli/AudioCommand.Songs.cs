using OpenTail.Stingray.Diffusion.Songs;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Cli;

public sealed partial class AudioCommand
{
    public sealed partial class Settings
    {
        internal SongScore SongScore => Score switch { "none" => SongScore.None, "melody" => SongScore.Melody, _ => SongScore.Full };

        private string? ValidateSong()
        {
            if (EncoderDirectory is not null) return "--encoder-dir is not for a song model: everything is in its one file.";
            if (Lyrics is not null && LyricsFile is not null) return "Give --lyrics or --lyrics-file, not both.";
            if (LyricsFile is not null && !File.Exists(LyricsFile)) return $"Lyrics not found: {LyricsFile}";
            if (Score is not (null or "full" or "melody" or "none")) return "--score is full, melody or none.";
            if (ScoreFile is not null && !File.Exists(ScoreFile)) return $"Score not found: {ScoreFile}";
            if (ScoreFile is not null && Score == "none") return "--score none and --score-file exclude each other.";
            if (Duration is { } seconds && !(seconds is >= 1 and <= 360)) return "--duration of a song must be 1 to 360 seconds.";
            return null;
        }
    }

    /// <summary>The graphics chip, if there is one and it is not declined.</summary>
    private static VulkanBackend? GpuFor(string backend)
    {
        if (backend == "cpu") return null;
        try { return new VulkanBackend(); }
        catch (Exception) when (backend == "auto") { return null; }
    }

    /// <summary>A song: the sound, and the score that it follows beside it.</summary>
    private static int Sing(Settings settings, CancellationToken cancellation)
    {
        try
        {
            using var gpu = GpuFor(settings.Backend);
            using var pipeline = SongPipelines.Load(settings.Model!, gpu);
            var song = pipeline.Generate(new SongRequest
            {
                Style = settings.Prompt!,
                Lyrics = settings.LyricsFile is { } file ? File.ReadAllText(file) : settings.Lyrics ?? "",
                Score = settings.SongScore,
                GivenScore = settings.ScoreFile is { } score ? File.ReadAllText(score) : null,
                MostSeconds = settings.Duration ?? 120,
                Steps = settings.Steps,
                Seed = settings.Seed,
                Status = text => Console.Error.WriteLine($"[Song] {text}"),
                Progress = (step, total) => Console.Error.WriteLine($"[Song] step {step}/{total}"),
            }, cancellation);
            song.Save(settings.Output);
            Console.WriteLine($"Audio saved: {Path.GetFullPath(settings.Output)} ({song.Seconds:0.0} s{(song.Ended ? "" : ", cut at the longest time allowed")})");
            if (song.Score is not null && settings.ScoreFile is null)
            {
                string scorePath = Path.ChangeExtension(settings.Output, ".abc");
                File.WriteAllText(scorePath, song.Score);
                Console.WriteLine($"Score saved: {Path.GetFullPath(scorePath)}");
            }
            return 0;
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Audio generation failed: {ex.Message}");
            return 1;
        }
    }
}
