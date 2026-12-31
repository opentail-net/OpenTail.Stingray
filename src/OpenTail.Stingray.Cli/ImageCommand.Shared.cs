using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>Prints one error line and gives the exit code.</summary>
    private static int Fail(string message)
    {
        AnsiConsole.ErrorLine($"[red]Error:[/] {Markup.Escape(message)}");
        return 1;
    }

    /// <summary>The prompt reader and the picture decoder: as asked, else beside the model. False, with an error printed, when one is missing.</summary>
    private static bool FindReaderAndDecoder(string? askedEncoder, string? askedVae, (string Needed, string? Path)[] parts, out string encoder, out string vae)
    {
        encoder = askedEncoder ?? parts[0].Path ?? "";
        vae = askedVae ?? parts[1].Path ?? "";
        return RequireFile(encoder, "--qwen-encoder", parts[0].Needed) && RequireFile(vae, "--vae", parts[1].Needed);
    }

    /// <summary>The prompt reader's eye: as asked, else the mmproj file in its folder. False, with an error printed, when there is none.</summary>
    private static bool FindEye(Settings s, string encoderPath, string eyeName, out string? eye)
    {
        eye = s.QwenEyePath ?? ModelFiles.EyeOf(encoderPath);
        return RequireFile(eye, "--qwen-eye", eyeName);
    }

    /// <summary>Says which of the guidance options were given but do nothing.</summary>
    /// <param name="guidance">Null when the model runs without guidance.</param>
    private static void NoteUnusedGuidance(Settings s, float? guidance, string model = "Turbo")
    {
        bool negative = !string.IsNullOrWhiteSpace(s.NegativePrompt);
        if (guidance is null && (negative || s.CfgScale > 1))
            AnsiConsole.MarkupLine($"[yellow]Note:[/] {model} runs without guidance; --cfg-scale and --negative-prompt are not used.");
        else if (guidance <= 1 && negative)
            AnsiConsole.MarkupLine("[yellow]Note:[/] --negative-prompt is only used with a --cfg-scale above 1.");
    }

    /// <param name="size">The picture's size and how it is drawn.</param>
    /// <param name="changes">The picture that is changed, or null.</param>
    private static void PrintHeader(Settings s, string title, string modelPath, string size, string output, string? changes = null)
    {
        AnsiConsole.MarkupLine($"[bold]{Markup.Escape(title)}[/]");
        AnsiConsole.MarkupLine($"[dim]Model:[/]    {Markup.Escape(modelPath)}");
        DescribeLoras(s);
        AnsiConsole.MarkupLine($"[dim]Size:[/]     {size}  seed={s.Seed}");
        if (changes is not null) AnsiConsole.MarkupLine($"[dim]Changes:[/]  {Markup.Escape(changes)}");
        AnsiConsole.MarkupLine($"[dim]Output:[/]   {Markup.Escape(output)}");
        AnsiConsole.WriteLine();
    }

    /// <summary>Loads the upscaler, the graphics device and the model, and draws. Whatever goes wrong becomes one error line.</summary>
    private static int LoadAndDraw<TPipeline>(Settings s, string output, int deviceIndex, bool deviceNone, Func<VulkanBackend?, TPipeline> load,
        Action<TPipeline, RRDBNet?, Action<int, int>, Action<string>> generate) where TPipeline : IDiffusionPipeline
    {
        try
        {
            var sw = Stopwatch.StartNew();
            using var upscaler = s.UpscalerPath is null ? null : RRDBNet.Load(s.UpscalerPath, null);
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            if (gpu is VulkanBackend) VulkanBackend.ResetGpuProfile();
            using var pipeline = load(gpu);
            int code = Draw(s, sw, output, (progress, status) => generate(pipeline, upscaler, progress, status));
            VulkanBackend.PrintGpuMemoryProfile("picture route");   // diagnostic only: STINGRAY_PROFILE_GPU_SPLIT=1
            return code;
        }
        catch (Exception ex)
        {
            return Fail(ex.Message);
        }
    }
}
