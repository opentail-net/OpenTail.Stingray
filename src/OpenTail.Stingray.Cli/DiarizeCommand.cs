using System.Globalization;
using System.Text;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Nemotron3Diar;

namespace OpenTail.Stingray.Cli;

/// <summary>Who speaks when in a recording.</summary>
public sealed class DiarizeCommand : Command<DiarizeCommand.Settings>
{
    internal const string ModelFile = "nemotron-3-diarization-bf16.gguf";

    public sealed class Settings : CommandSettings
    {
        [CommandOption("-i|--input <PATH>", Positional = true)]
        [Description("The recording, a WAV file.")]
        public string? InputPath { get; init; }

        [CommandOption("-m|--model <PATH>")]
        [Description("The Nemotron 3 Diarization model, a .gguf file. If omitted, nemotron-3-diarization-bf16.gguf is searched for under ./models.")]
        public string? Model { get; init; }

        [CommandOption("-o|--output <PATH>")]
        [Description("Optional output file for the turns in the RTTM format, which other diarization tools read.")]
        public string? OutputPath { get; init; }
    }

    /// <summary>Opens the model, or says on the error output why not and returns null.</summary>
    internal static ISpeakerDiarizer? Open(string? model)
    {
        model ??= SttCommand.FindModelsFile(Path.Combine("stt", "nemotron-3-diarization", ModelFile)) ?? SttCommand.FindModelsFile(ModelFile);
        if (model is not null && File.Exists(model)) return Nemotron3DiarPipeline.Load(model);
        AnsiConsole.ErrorLine($"[red]Error:[/] speaker model not found: {Markup.Escape(model ?? ModelFile + " (looked under ./models)")}. It is at huggingface.co/audio-cpp/Nemotron-3-Diarization-GGUF");
        return null;
    }

    protected override int Execute(Settings s, CancellationToken cancellation)
    {
        if (string.IsNullOrWhiteSpace(s.InputPath))
        {
            AnsiConsole.ErrorLine("[red]Error:[/] input audio file is required. Usage: stingray diarize <audio.wav> [-o <turns.rttm>]");
            return ExitCodes.Usage;
        }
        if (!File.Exists(s.InputPath))
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] audio file not found: {Markup.Escape(Path.GetFullPath(s.InputPath))}");
            return ExitCodes.NoInput;
        }
        var clock = Stopwatch.StartNew();
        using var diarizer = Open(s.Model);
        if (diarizer is null) return ExitCodes.NoInput;
        double loading = clock.Elapsed.TotalSeconds;
        var (samples, rate, _) = WavReader.ReadWav(s.InputPath);
        clock.Restart();
        var turns = diarizer.Diarize(samples, rate, cancellation);
        double took = clock.Elapsed.TotalSeconds, length = samples.Length / (double)rate;

        foreach (var turn in turns) Console.WriteLine($"[{SttCommand.Clock(turn.Start)} --> {SttCommand.Clock(turn.End)}] {turn.Name}");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{turns.Select(turn => turn.Speaker).Distinct().Count()} speakers, {turns.Count} turns in {length:F1} s of sound; loaded in {loading:F2} s, took {took:F2} s ({length / Math.Max(took, 0.001):F0}x real-time)"));
        if (!string.IsNullOrEmpty(s.OutputPath))
        {
            File.WriteAllText(s.OutputPath, Rttm(Path.GetFileNameWithoutExtension(s.InputPath), turns));
            Console.WriteLine($"Saved output to: {Path.GetFullPath(s.OutputPath)}");
        }
        return 0;
    }

    /// <summary>One line for each turn: the recording, where the turn starts, how long it is, and who.</summary>
    internal static string Rttm(string recording, IReadOnlyList<SpeakerTurn> turns)
    {
        var text = new StringBuilder();
        foreach (var turn in turns)
            text.Append(CultureInfo.InvariantCulture, $"SPEAKER {recording.Replace(' ', '_')} 1 {turn.Start.TotalSeconds:F2} {(turn.End - turn.Start).TotalSeconds:F2} <NA> <NA> {turn.Name} <NA> <NA>\n");
        return text.ToString();
    }
}
