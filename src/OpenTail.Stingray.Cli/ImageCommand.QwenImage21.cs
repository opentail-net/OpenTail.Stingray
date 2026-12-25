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
        if (QwenImage21Pipeline.SizeError(width, height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, modelPath, "Qwen3VL-8B-Instruct-Q8_0.gguf", "qwen_image_2.1_vae_bf16.safetensors", out string encoder, out string vae))
            return 1;
        string? eye = null;
        if (picture is not null && !FindEye(s, encoder, "mmproj-Qwen3VL-8B-Instruct-F16.gguf", out eye)) return 1;

        bool turbo = QwenImage21Pipeline.IsTurboFile(modelPath);
        int steps = turbo ? QwenImage21Pipeline.TurboSteps : s.Steps > 0 ? s.Steps : QwenImage21Pipeline.DefaultSteps;
        if (turbo && s.Steps > 0 && s.Steps != steps)
            AnsiConsole.MarkupLine($"[yellow]Note:[/] Turbo has a fixed schedule of {steps} steps; --steps is not used.");
        NoteUnusedGuidance(s, turbo ? null : s.CfgScale);
        PrintHeader(s, $"Qwen-Image 2.1{(turbo ? " Turbo" : "")} (32-layer DiT + Qwen3-VL)", modelPath,
            $"{width}×{height}  steps={steps}  guidance={(turbo || s.CfgScale <= 1 ? "none" : $"{s.CfgScale:0.0#}")}", output, picture is null ? null : s.InitImagePath);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => QwenImage21Pipeline.Load(modelPath, encoder, vae, gpu, eye),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output, progress, upscaler, s.UpscaleBlend, status,
                steps: steps, guidance: s.CfgScale, negativePrompt: s.NegativePrompt, pictures: picture is null ? null : [picture]));
    }
}
