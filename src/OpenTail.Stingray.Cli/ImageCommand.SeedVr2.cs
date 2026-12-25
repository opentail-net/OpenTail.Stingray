using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.SeedVr2;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsSeedVr2(string path) => SeedVr2Pipeline.IsSeedVr2File(path);

    /// <summary>Enlarges <c>--init-image</c>. The picture and <c>--enlarge</c> decide the size, and there is no prompt.</summary>
    private static int RunSeedVr2(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        if (string.IsNullOrWhiteSpace(s.InitImagePath)) return Fail("SeedVR2 enlarges a picture: give it one with --init-image <path>.");
        if (!TryReadPicture(s.InitImagePath, out byte[] rgb, out int width, out int height)) return 1;
        float factor = s.Enlarge ?? SeedVr2Pipeline.DefaultFactor;
        if (SeedVr2Pipeline.SizeFor(width, height, factor).Error is { } error) return Fail(error);
        var (needed, beside) = SeedVr2Pipeline.Converter(modelPath);
        string? converter = s.VaePath ?? beside;
        if (!RequireFile(converter, "--vae", needed)) return 1;

        if (!string.IsNullOrWhiteSpace(s.Prompt)) AnsiConsole.MarkupLine("[yellow]Note:[/] SeedVR2 goes by the picture alone; the prompt is not used.");
        return Enlarge(s, modelPath, converter!, s.InitImagePath, rgb, width, height, factor, deviceIndex, deviceNone);
    }

    /// <summary>What speaks against SeedVR2 as the <c>--upscaler</c> of this model, or null. Asked before the picture is drawn, which can take minutes.</summary>
    private static string? UnusableEnlarger(Settings s, string modelPath)
    {
        if (IsSeedVr2(modelPath)) return s.Upscaler is null ? null : "SeedVR2 enlarges the picture itself; --upscaler does not go with it.";
        if (s.SeedVr2Path is not { } path) return null;
        if (!IsKrea2(modelPath) && !IsZImage(modelPath) && !IsSdxl(modelPath) && (IsWan(modelPath) || IsHunyuanVideo(modelPath) || IsLtxVideo(modelPath))) return $"SeedVR2 enlarges single pictures here, not the video of {Path.GetFileName(modelPath)}.";
        if (s.UpscaleBlend != 1f) return "--upscale-blend works with Real-ESRGAN, not with SeedVR2.";
        if (s.Enlarge is not (null or (>= 1f and <= SeedVr2Pipeline.LargestFactor))) return SeedVr2Pipeline.SizeFor(64, 64, s.Enlarge.Value).Error;
        if (!File.Exists(path)) return $"Upscaler not found: {path}";
        return SeedVr2Pipeline.Converter(path) is (var needed, null) ? $"SeedVR2 needs its converter beside it: {needed}" : null;
    }

    /// <summary>Enlarges the picture that a model has just drawn, in its place, as far as <c>--enlarge</c> says or the largest size allows.</summary>
    private static int EnlargeDrawn(Settings s, string enlarger, int deviceIndex, bool deviceNone)
    {
        string drawn = s.OutputPath ?? "output.png";
        if (!TryReadPicture(drawn, out byte[] rgb, out int width, out int height)) return 1;
        float asked = s.Enlarge ?? SeedVr2Pipeline.DefaultFactor, factor = SeedVr2Pipeline.LargestFactorFor(width, height, asked);
        if (factor < asked) AnsiConsole.MarkupLine($"[yellow]Note:[/] {width}x{height} is enlarged {factor:0.##} times, not {asked:0.##}: SeedVR2 makes pictures of up to 2048x2048 here.");
        AnsiConsole.WriteLine();
        return Enlarge(s, enlarger, SeedVr2Pipeline.Converter(enlarger).Path!, drawn, rgb, width, height, factor, deviceIndex, deviceNone);
    }

    private static int Enlarge(Settings s, string modelPath, string converter, string from, byte[] rgb, int width, int height, float factor, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        var (newWidth, newHeight, _) = SeedVr2Pipeline.SizeFor(width, height, factor);
        PrintHeader(s, "SeedVR2 3B (32-layer transformer, one step)", modelPath, $"{width}×{height} to {newWidth}×{newHeight}", output, from);
        try
        {
            var sw = Stopwatch.StartNew();
            using var gpu = VulkanIfAsked(s, deviceIndex, deviceNone, byDefault: true);
            var pipeline = SeedVr2Pipeline.Load(modelPath, converter, gpu);
            return Draw(s, sw, output, (_, status) => PngWriter.Write(output, pipeline.Enlarge(Planar(rgb, width * height), width, height, factor, s.Seed, status), newWidth, newHeight));
        }
        catch (Exception ex)
        {
            return Fail(ex.Message);
        }
    }
}
