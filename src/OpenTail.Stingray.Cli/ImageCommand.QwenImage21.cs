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
        int width = s.Width, height = s.Height;
        if (!TryLoadInitImage(s.InitImagePath, ref width, ref height, out float[]? picture)) return 1;
        if (QwenImage21Pipeline.SizeError(width, height) is { } sizeError)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(sizeError)}");
            return 1;
        }
        if (!RequireFile(s.QwenEncoderPath, "--qwen-encoder", "Qwen3VL-8B-Instruct-Q8_0.gguf")
            || !RequireFile(s.VaePath, "--vae", "qwen_image_2.1_vae_bf16.safetensors"))
            return 1;
        string? eye = null;
        if (picture is not null)
        {
            eye = s.QwenEyePath ?? Directory.EnumerateFiles(Path.GetDirectoryName(Path.GetFullPath(s.QwenEncoderPath!))!, "mmproj*.gguf").Order(StringComparer.Ordinal).FirstOrDefault();
            if (!RequireFile(eye, "--qwen-eye", "mmproj-Qwen3VL-8B-Instruct-F16.gguf")) return 1;
        }

        try
        {
            var sw = Stopwatch.StartNew();
            using var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, null);
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            using var pipeline = QwenImage21Pipeline.Load(modelPath, s.QwenEncoderPath!, s.VaePath!, gpu, eye);
            int steps = pipeline.IsTurbo ? QwenImage21Pipeline.TurboSteps : s.Steps > 0 ? s.Steps : QwenImage21Pipeline.DefaultSteps;
            if (pipeline.IsTurbo && s.Steps > 0 && s.Steps != steps)
                AnsiConsole.MarkupLine($"[yellow]Note:[/] Turbo has a fixed schedule of {steps} steps; --steps is not used.");
            if (pipeline.IsTurbo && (s.CfgScale > 1 || !string.IsNullOrWhiteSpace(s.NegativePrompt)))
                AnsiConsole.MarkupLine("[yellow]Note:[/] Turbo runs without guidance; --cfg-scale and --negative-prompt are not used.");
            if (!pipeline.IsTurbo && s.CfgScale <= 1 && !string.IsNullOrWhiteSpace(s.NegativePrompt))
                AnsiConsole.MarkupLine("[yellow]Note:[/] --negative-prompt is only used with a --cfg-scale above 1.");

            AnsiConsole.MarkupLine($"[bold]Qwen-Image 2.1{(pipeline.IsTurbo ? " Turbo" : "")} (32-layer DiT + Qwen3-VL)[/]");
            AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
            AnsiConsole.MarkupLine($"[dim]Size:[/]     {width}×{height}  steps={steps}  guidance={(pipeline.IsTurbo || s.CfgScale <= 1 ? "none" : $"{s.CfgScale:0.0#}")}  seed={s.Seed}");
            if (picture is not null) AnsiConsole.MarkupLine($"[dim]Changes:[/]  {Markup.Escape(s.InitImagePath!)}");
            AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
            AnsiConsole.WriteLine();
            AnsiConsole.Status()
                .Spinner(Spinner.Known.Dots)
                .SpinnerStyle(Style.Parse("blue"))
                .Start("Loading…", ctx => pipeline.Generate(s.Prompt!, width, height, s.Seed, output,
                    progress: (step, total) =>
                    {
                        ctx.Status($"Denoising step {step}/{total}…");
                        if (s.Verbose) AnsiConsole.MarkupLine($"[dim]step {step}/{total} at {sw.Elapsed.TotalSeconds:F1}s[/]");
                    },
                    upscaler: upscaler, upscaleBlend: s.UpscaleBlend, status: text =>
                    {
                        ctx.Status($"{Markup.Escape(text)}…");
                        if (s.Verbose) AnsiConsole.MarkupLine($"[dim]{Markup.Escape(text)} at {sw.Elapsed.TotalSeconds:F1}s[/]");
                    }, steps: steps, guidance: s.CfgScale, negativePrompt: s.NegativePrompt,
                    pictures: picture is null ? null : [picture]));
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
