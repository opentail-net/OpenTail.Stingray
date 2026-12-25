using OpenTail.Stingray.Diffusion.Ideogram;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsIdeogram(string path) => IdeogramPipeline.IsIdeogramFile(path);

    private static int RunIdeogram(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int width = s.Width, height = s.Height;
        if (!TryLoadPictures(s, ref width, ref height, out float[][] pictures)) return 1;
        if (IdeogramPipeline.SizeError(width, height, pictures.Length > 0) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, IdeogramPipeline.Parts(modelPath), out string reader, out string vae))
            return 1;
        bool turbo = !string.IsNullOrWhiteSpace(s.TurboPath);
        if (turbo && !File.Exists(s.TurboPath)) return Fail($"--turbo file not found: {s.TurboPath}");
        int steps = s.Steps > 0 ? s.Steps : turbo ? IdeogramPipeline.TurboSteps(s.TurboPath!) : IdeogramPipeline.DefaultSteps;
        Diffusion.LoraFile[] addOns = turbo ? [.. LorasOf(s), new(s.TurboPath!)] : LorasOf(s);
        NoteUnusedGuidance(s, guidance: null, "Ideogram 4.6");
        PrintHeader(s, $"Ideogram 4.6{(turbo ? $" with the turbo add-on {Path.GetFileName(s.TurboPath)}" : "")} (34-layer transformer + Qwen3-VL 8B + FLUX.2 decoder)", modelPath, $"{width}×{height}  steps={steps}", output,
            pictures.Length == 0 ? null : string.Join(", ", s.InitImagePaths!));
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => IdeogramPipeline.Load(modelPath, reader, vae, gpu, addOns),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, pictures.Length == 0 ? null : pictures));
    }
}
