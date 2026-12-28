using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.KandinskyImageSR;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    private static bool IsKandinskyFlash(string path) => KandinskyFlashPipeline.IsFlashGguf(path);

    private static int RunKandinskyFlash(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        if (string.IsNullOrWhiteSpace(s.InitImagePath))
            return Fail("Kandinsky Flash needs one input picture. Supply it with --init-image.");
        float factor = s.Enlarge ?? KandinskyFlashPipeline.DefaultFactor;
        if (factor is not (1 or 2 or 4))
            return Fail("Kandinsky Flash supports --enlarge 1, 2 or 4.");
        if (s.Upscaler is not null)
            return Fail("Kandinsky Flash enlarges the input directly. Use --enlarge.");
        if (!RequireFile(s.VaePath, "--vae", "vae/diffusion_pytorch_model.safetensors")) return 1;
        if (!TryReadPicture(s.InitImagePath, out byte[] rgb, out int width, out int height)) return 1;

        string output = s.OutputPath ?? "output.png";
        if (!string.IsNullOrWhiteSpace(s.Prompt))
            AnsiConsole.MarkupLine("[yellow]Note:[/] Kandinsky Flash uses the input picture alone.");
        try
        {
            int scale = (int)factor;
            int outputWidth = checked(width * scale), outputHeight = checked(height * scale);
            PrintHeader(s, "Kandinsky ImageSR 2.0 Flash (experimental)", modelPath,
                $"{width}×{height} to {outputWidth}×{outputHeight}", output, s.InitImagePath);
            AnsiConsole.MarkupLine("[dim]Transformer:[/] CPU");
            var sw = Stopwatch.StartNew();
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            return Draw(s, sw, output, (_, status) => PngWriter.Write(output,
                KandinskyFlashPipeline.Enlarge(modelPath, s.VaePath!, Planar(rgb, checked(width * height)),
                    width, height, scale, gpu, status), outputWidth, outputHeight));
        }
        catch (Exception ex)
        {
            return Fail(ex.Message);
        }
    }
}
