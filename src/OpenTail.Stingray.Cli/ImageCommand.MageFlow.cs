using System.Text.RegularExpressions;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.MageFlow;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>Mage-Flow by its file name, with "mage" as a word of its own ("image" holds it too); its tensors are named like the first Qwen-Image's.</summary>
    internal static bool IsMageFlow(string path) => MageFlowName().IsMatch(Path.GetFileName(path));

    [GeneratedRegex("(?<![a-z])mage[-_ ]?flow", RegexOptions.IgnoreCase)]
    private static partial Regex MageFlowName();

    private static int RunMageFlow(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int width = s.Width, height = s.Height;
        if (!TryLoadInitImage(s.InitImagePath, ref width, ref height, out float[]? picture)) return 1;
        bool edits = MageFlowPipeline.IsEditFile(modelPath);
        if (edits && picture is null)
        {
            AnsiConsole.ErrorLine("[red]Error:[/] Mage-Flow Edit Turbo changes a picture: give it one with [yellow]--init-image <path>[/].");
            return 1;
        }
        if (MageFlowPipeline.SizeError(width, height) is { } sizeError)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(sizeError)}");
            return 1;
        }
        const string encoderName = "Qwen3-VL-4B-Instruct-Q4_K_M.gguf", vaeName = "mage_flow_vae_bf16.safetensors";
        string? encoder = s.QwenEncoderPath ?? BesideModel(modelPath, encoderName), vae = s.VaePath ?? BesideModel(modelPath, vaeName);
        if (!RequireFile(encoder, "--qwen-encoder", encoderName) || !RequireFile(vae, "--vae", vaeName))
            return 1;
        string? eye = null;
        if (edits)
        {
            eye = s.QwenEyePath ?? EyeBeside(encoder!);
            if (!RequireFile(eye, "--qwen-eye", "mmproj-Qwen3VL-4B-Instruct-F16.gguf")) return 1;
        }
        int steps = s.Steps > 0 ? s.Steps : MageFlowPipeline.DefaultSteps;
        if (s.CfgScale > 1 || !string.IsNullOrWhiteSpace(s.NegativePrompt))
            AnsiConsole.MarkupLine("[yellow]Note:[/] Turbo runs without guidance; --cfg-scale and --negative-prompt are not used.");

        AnsiConsole.MarkupLine($"[bold]Mage-Flow {(edits ? "Edit " : "")}Turbo (12-layer DiT + Qwen3-VL 4B)[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {width}×{height}  steps={steps}  seed={s.Seed}");
        if (picture is not null) AnsiConsole.MarkupLine($"[dim]Changes:[/]  {Markup.Escape(s.InitImagePath!)}");
        AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
        AnsiConsole.WriteLine();

        try
        {
            var sw = Stopwatch.StartNew();
            using var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, null);
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            using var pipeline = MageFlowPipeline.Load(modelPath, encoder!, vae!, gpu, eye);
            return Draw(s, sw, output, (progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, picture is null ? null : [picture]));
        }
        catch (Exception ex)
        {
            AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(ex.Message)}");
            return 1;
        }
    }
}
