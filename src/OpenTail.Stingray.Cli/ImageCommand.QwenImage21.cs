using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsQwenImage21(string path) => QwenImage21Pipeline.IsQwenImage21File(path);

    private static int RunQwenImage21(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int width = s.Width, height = s.Height;
        if (!TryLoadPictures(s, ref width, ref height, out float[][] pictures)) return 1;
        if (QwenImage21Pipeline.SizeError(width, height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, QwenImage21Pipeline.Parts(modelPath), out string encoder, out string vae))
            return 1;
        string? eye = null;
        if (pictures.Length > 0 && !FindEye(s, encoder, "mmproj-Qwen3VL-8B-Instruct-F16.gguf", out eye)) return 1;

        IReadOnlyList<OpenTail.Stingray.Diffusion.LoraFile> loras = LorasOf(s);
        bool turbo = QwenImage21Pipeline.UsesTurboSchedule(modelPath, loras);
        int steps = turbo ? QwenImage21Pipeline.TurboSteps : s.Steps > 0 ? s.Steps : QwenImage21Pipeline.DefaultSteps;
        if (turbo && s.Steps > 0 && s.Steps != steps)
            AnsiConsole.MarkupLine($"[yellow]Note:[/] Turbo has a fixed schedule of {steps} steps; --steps is not used.");
        NoteUnusedGuidance(s, turbo ? null : s.CfgScale);
        PrintHeader(s, $"Qwen-Image 2.1{(turbo ? " Turbo" : "")} (32-layer DiT + Qwen3-VL)", modelPath,
            $"{width}×{height}  steps={steps}  guidance={(turbo || s.CfgScale <= 1 ? "none" : $"{s.CfgScale:0.0#}")}", output, pictures.Length == 0 ? null : string.Join(", ", s.InitImagePaths!));
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => QwenImage21Pipeline.Load(modelPath, encoder, vae, gpu, eye, loras),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output, progress, upscaler, s.UpscaleBlend, status,
                steps: steps, guidance: s.CfgScale, negativePrompt: s.NegativePrompt, pictures: pictures.Length == 0 ? null : pictures));
    }
}
