using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Krea2;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>Krea-2 by its file name. FLUX.1 Krea dev (<c>flux1-krea-dev</c>) is a FLUX.1 and goes there.</summary>
    internal static bool IsKrea2(string path)
    {
        string name = Path.GetFileName(path);
        return name.Contains("krea", StringComparison.OrdinalIgnoreCase) && !name.Contains("flux", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>A file in the model's folder, else in the folder above, else null.</summary>
    private static string? BesideModel(string modelPath, string fileName)
    {
        var folder = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        foreach (var directory in new[] { folder, Path.GetDirectoryName(folder) })
            if (directory is not null && Path.Combine(directory, fileName) is var path && File.Exists(path))
                return path;
        // Then the other folders beside the model's own, by name: a text encoder often sits in another model's folder.
        var parent = Path.GetDirectoryName(folder);
        if (folder is not null && parent is not null)
            foreach (var sibling in Directory.GetDirectories(parent).OrderBy(d => Path.GetFileName(d), StringComparer.OrdinalIgnoreCase))
                if (File.Exists(Path.Combine(sibling, fileName)))
                    return Path.Combine(sibling, fileName);
        return null;
    }

    private static int RunKrea2(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (Krea2Pipeline.SizeError(s.Width, s.Height) is { } sizeError)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(sizeError)}");
            return 1;
        }
        const string encoderName = "Qwen3-VL-4B-Instruct-Q4_K_M.gguf", vaeName = "qwen_image_vae.safetensors";
        string? encoder = s.QwenEncoderPath ?? BesideModel(modelPath, encoderName), vae = s.VaePath ?? BesideModel(modelPath, vaeName);
        if (!RequireFile(encoder, "--qwen-encoder", encoderName) || !RequireFile(vae, "--vae", vaeName))
            return 1;

        bool raw = Krea2Pipeline.IsRawFile(modelPath);
        int steps = s.Steps > 0 ? s.Steps : raw ? Krea2Pipeline.RawSteps : Krea2Pipeline.DefaultSteps;
        float guidance = raw ? (s.CfgScale >= 0 ? s.CfgScale : Krea2Pipeline.RawGuidance) : -1f;
        if (!raw && (s.CfgScale > 1 || !string.IsNullOrWhiteSpace(s.NegativePrompt)))
            AnsiConsole.MarkupLine("[yellow]Note:[/] Turbo runs without guidance; --cfg-scale and --negative-prompt are not used.");
        if (raw && guidance <= 1 && !string.IsNullOrWhiteSpace(s.NegativePrompt))
            AnsiConsole.MarkupLine("[yellow]Note:[/] --negative-prompt is only used with a --cfg-scale above 1.");

        AnsiConsole.MarkupLine($"[bold]Krea-2 {(raw ? "Raw" : "Turbo")} (DiT + Qwen3-VL 4B)[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        string guidanceText = raw ? $"  guidance={(guidance > 1 ? $"{guidance:0.0#}" : "none")}" : "";
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {s.Width}×{s.Height}  steps={steps}{guidanceText}  seed={s.Seed}");
        AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
        AnsiConsole.WriteLine();

        try
        {
            var sw = Stopwatch.StartNew();
            using var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, null);
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            using var pipeline = Krea2Pipeline.Load(modelPath, encoder!, vae!, gpu);
            AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .SpinnerStyle(Style.Parse("blue"))
                .Start("Loading…", ctx => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output,
                    progress: (step, total) =>
                    {
                        ctx.Status($"Denoising step {step}/{total}…");
                        if (s.Verbose) AnsiConsole.MarkupLine($"[dim]step {step}/{total} at {sw.Elapsed.TotalSeconds:F1}s[/]");
                    },
                    upscaler: upscaler, upscaleBlend: s.UpscaleBlend, status: text =>
                    {
                        ctx.Status($"{Markup.Escape(text)}…");
                        if (s.Verbose) AnsiConsole.MarkupLine($"[dim]{Markup.Escape(text)} at {sw.Elapsed.TotalSeconds:F1}s[/]");
                    }, steps: steps, guidance: guidance, negativePrompt: s.NegativePrompt));
            AnsiConsole.MarkupLine($"[green]✓[/] Image saved: [cyan]{Markup.Escape(Path.GetFullPath(output))}[/] in [yellow]{sw.Elapsed.TotalSeconds:F1}s[/]");
            return 0;
        }
        catch (Exception ex)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(ex.Message)}");
            return 1;
        }
    }
}
