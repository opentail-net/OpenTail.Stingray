using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.Flux3Klein;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>FLUX.3 Klein by its file name: <c>flux3</c>, <c>flux.3</c>, <c>flux-3</c> or <c>flux_3</c>, in any case.</summary>
    internal static bool IsFlux3(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        return name.Contains("flux3", StringComparison.OrdinalIgnoreCase) || name.Contains("flux.3", StringComparison.OrdinalIgnoreCase)
            || name.Contains("flux-3", StringComparison.OrdinalIgnoreCase) || name.Contains("flux_3", StringComparison.OrdinalIgnoreCase);
    }

    private static int RunFlux3(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (Flux3KleinPipeline.SizeError(s.Width, s.Height) is { } sizeError)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(sizeError)}");
            return 1;
        }
        const string encoderName = "Qwen3-VL-4B-Instruct-Q4_K_M.gguf", vaeName = "flux2-vae.safetensors";
        string? encoder = s.QwenEncoderPath ?? s.TextEncoderPath ?? BesideModel(modelPath, encoderName), vae = s.VaePath ?? BesideModel(modelPath, vaeName);
        if (!RequireFile(encoder, "--qwen-encoder", encoderName) || !RequireFile(vae, "--vae", vaeName))
            return 1;
        if (!string.IsNullOrWhiteSpace(s.TurboPath) && !File.Exists(s.TurboPath))
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] --turbo file not found: {Markup.Escape(s.TurboPath)}");
            return 1;
        }

        try
        {
            bool quick = Flux3KleinPipeline.IsQuickModel(modelPath);
            bool turbo = !string.IsNullOrWhiteSpace(s.TurboPath);
            int steps = s.Steps > 0 ? s.Steps : turbo ? 8 : quick ? Flux3KleinPipeline.QuickSteps : Flux3KleinPipeline.SlowSteps;
            if (turbo && Flux3KleinPipeline.TurboError(quick, steps) is { } turboError)
            {
                AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(turboError)}");
                return 1;
            }
            // The quick model and the turbo add-on both run without guidance.
            float guidance = quick || turbo ? -1f : s.CfgScale >= 0 ? s.CfgScale : Flux3KleinPipeline.SlowGuidance;
            if ((quick || turbo) && (s.CfgScale > 1 || !string.IsNullOrWhiteSpace(s.NegativePrompt)))
                AnsiConsole.MarkupLine($"[yellow]Note:[/] {(turbo ? "The turbo add-on" : "The quick model")} runs without guidance; --cfg-scale and --negative-prompt are not used.");
            if (!quick && !turbo && guidance <= 1 && !string.IsNullOrWhiteSpace(s.NegativePrompt))
                AnsiConsole.MarkupLine("[yellow]Note:[/] --negative-prompt is only used with a --cfg-scale above 1.");

            string kind = turbo ? "slow model with the turbo add-on" : quick ? "quick" : "slow";
            AnsiConsole.MarkupLine($"[bold]FLUX.3 Klein {kind} (transformer + Qwen3-VL 4B + FLUX.2 decoder)[/]");
            if (turbo) AnsiConsole.MarkupLine($"[dim]Turbo:[/]    {Markup.Escape(Path.GetFileName(s.TurboPath!))}");
            AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
            string guidanceText = !quick && guidance > 1 ? $"  guidance={guidance:0.0#}" : "";
            AnsiConsole.MarkupLine($"[dim]Size:[/]     {s.Width}×{s.Height}  steps={steps}{guidanceText}  seed={s.Seed}");
            AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
            AnsiConsole.WriteLine();

            var sw = Stopwatch.StartNew();
            using var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, null);
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            using var pipeline = Flux3KleinPipeline.Load(modelPath, encoder!, vae!, gpu, turboPath: s.TurboPath);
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
