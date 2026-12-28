using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>Why the finished picture cannot be checked, or null. Asked before drawing.</summary>
    private static string? UnusableCheck(Settings s, string modelPath)
    {
        if (!s.Checks) return null;
        if (s.InitImagePath is not null || s.VideoFrames > 1 || IsSeedVr2(modelPath) || IsKandinskyFlash(modelPath) || IsWan(modelPath) || IsHunyuanVideo(modelPath))
            return "--check counts what a prompt asks for in a picture drawn from that prompt alone, not in an edit or a video.";
        if (s.RedrawWith is { } other && !File.Exists(other)) return $"--redraw-with: model not found: {other}";
        var (reader, eye) = PictureCheck.FindReader(modelPath, s.QwenEncoderPath, s.QwenEyePath);
        return reader is null || !File.Exists(reader) ? "--check needs a Qwen3-VL: Qwen3-VL-4B-Instruct-Q4_K_M.gguf beside the model, or --qwen-encoder <path>."
            : eye is null || !File.Exists(eye) ? $"--check needs the mmproj file of {Path.GetFileName(reader)}: beside it, or --qwen-eye <path>."
            : null;
    }

    /// <summary>Counts in the finished picture, says where it differs from the prompt, and lets the other model draw when it does.</summary>
    private static int CheckDrawn(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        try
        {
            if (CountIn(s, modelPath, output) || s.RedrawWith is not { } other) return 0;

            string first = Path.Combine(Path.GetDirectoryName(output) ?? "", Path.GetFileNameWithoutExtension(output) + "-first-try" + Path.GetExtension(output));
            File.Move(output, first, overwrite: true);
            AnsiConsole.MarkupLine($"[dim]Kept as {Markup.Escape(first)}; {Markup.Escape(Path.GetFileName(other))} draws it again.[/]\n");
            int result = DrawWith(s.ForOtherModel(other), other, deviceIndex, deviceNone);
            if (result == 0) CountIn(s, modelPath, output);
            return result;
        }
        catch (Exception ex)
        {
            return Fail($"The picture is finished ({output}), but it could not be checked: {ex.Message}");
        }
    }

    private static bool CountIn(Settings s, string modelPath, string picture)
    {
        var sw = Stopwatch.StartNew();
        var (reader, eye) = PictureCheck.FindReader(modelPath, s.QwenEncoderPath, s.QwenEyePath);
        PictureCount[] counts;
        using (var check = new PictureCheck(reader!, eye!)) counts = check.Count(s.Prompt!, picture);
        bool right = counts.All(c => c.Right);
        string verdict = counts.Length == 0 ? "the prompt asks for no numbers"
            : string.Join(", ", counts.Select(c => c.Right ? $"{c.Thing} {c.Asked}" : $"{c.Thing} {c.Found?.ToString() ?? "not seen"} instead of {c.Asked}"));
        AnsiConsole.MarkupLine($"{(right ? "[green]Check:[/]" : "[yellow]Check:[/]")} {Markup.Escape(verdict)} [dim]({sw.Elapsed.TotalSeconds:F1} s)[/]");
        return right;
    }
}
