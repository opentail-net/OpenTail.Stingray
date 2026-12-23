using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>A Qwen-Image 2.1 transformer is told by its tensor names: the older Qwen-Image files carry similar file names.</summary>
    internal static bool IsQwenImage21(string path)
    {
        if (!path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || !File.Exists(path)) return false;
        try
        {
            using var weights = GgufWeightLoader.Open(path);
            return weights.Contains("txt_in.text_norm.weight") && weights.Contains("modulation.1.weight")
                && weights.Contains("transformer_blocks.0.img_mlp.gate_up.weight");
        }
        catch { return false; }
    }

    private static int RunQwenImage21(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (QwenImage21Pipeline.SizeError(s.Width, s.Height) is { } sizeError)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(sizeError)}");
            return 1;
        }
        if (!RequireFile(s.QwenEncoderPath, "--qwen-encoder", "Qwen3VL-8B-Instruct-Q8_0.gguf")
            || !RequireFile(s.VaePath, "--vae", "qwen_image_2.1_vae_bf16.safetensors"))
            return 1;

        if (!Path.GetFileName(modelPath).Contains("turbo", StringComparison.OrdinalIgnoreCase))
            AnsiConsole.MarkupLine("[yellow]Note:[/] only the Turbo checkpoint's schedule is implemented; another Qwen-Image 2.1 file will give a poor picture.");
        if (s.Steps > 0 && s.Steps != QwenImage21Pipeline.Steps)
            AnsiConsole.MarkupLine($"[yellow]Note:[/] Turbo has a fixed schedule of {QwenImage21Pipeline.Steps} steps; --steps is not used.");
        if (s.CfgScale > 1 || !string.IsNullOrWhiteSpace(s.NegativePrompt))
            AnsiConsole.MarkupLine("[yellow]Note:[/] Turbo runs without guidance; --cfg-scale and --negative-prompt are not used.");

        AnsiConsole.MarkupLine("[bold]Qwen-Image 2.1 Turbo (32-layer DiT + Qwen3-VL)[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {s.Width}×{s.Height}  steps={QwenImage21Pipeline.Steps}  seed={s.Seed}");
        AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
        AnsiConsole.WriteLine();

        try
        {
            var sw = Stopwatch.StartNew();
            using var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, null);
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone);
            using var pipeline = QwenImage21Pipeline.Load(modelPath, s.QwenEncoderPath!, s.VaePath!, gpu);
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
                    }));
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
