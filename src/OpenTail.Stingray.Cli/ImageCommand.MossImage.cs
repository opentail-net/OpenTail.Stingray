using OpenTail.Stingray.Diffusion.MossImage;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsMossImage(string path) => MossImagePipeline.IsMossImageFile(path);

    private static int RunMossImage(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (MossImagePipeline.SizeError(s.Width, s.Height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath ?? s.TextEncoderPath, s.VaePath, MossImagePipeline.Parts(modelPath), out string reader, out string vae))
            return 1;
        bool turbo = !string.IsNullOrWhiteSpace(s.TurboPath);
        if (turbo && !File.Exists(s.TurboPath)) return Fail($"--turbo file not found: {s.TurboPath}");
        int steps = s.Steps > 0 ? s.Steps : turbo ? MossImagePipeline.TurboSteps : MossImagePipeline.DefaultSteps;
        float guidance = turbo ? 1f : s.CfgScale >= 0 ? s.CfgScale : MossImagePipeline.DefaultGuidance;   // the add-on is made for none
        NoteUnusedGuidance(s, turbo ? null : guidance, turbo ? "The turbo add-on" : "MOSS-Image");
        Diffusion.LoraFile[] addOns = turbo ? [.. LorasOf(s), new(s.TurboPath!)] : LorasOf(s);
        PrintHeader(s, $"MOSS-Image{(turbo ? $" with the turbo add-on {Path.GetFileName(s.TurboPath)}" : "")} (42-layer transformer + Qwen3.5 9B + FLUX.2 decoder)", modelPath,
            $"{s.Width}×{s.Height}  steps={steps}{(guidance > 1 ? $"  guidance={guidance:0.0#}" : "")}", output);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => MossImagePipeline.Load(modelPath, reader, vae, gpu, addOns),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, guidance, s.NegativePrompt));
    }
}
