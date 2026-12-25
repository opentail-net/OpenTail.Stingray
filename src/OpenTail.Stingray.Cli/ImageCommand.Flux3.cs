using OpenTail.Stingray.Diffusion.Flux3Klein;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>FLUX.3 Klein by its file name: <c>flux3</c>, <c>flux.3</c>, <c>flux-3</c> or <c>flux_3</c>, in any case.</summary>
    internal static bool IsFlux3(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        return name.Contains("flux3", StringComparison.OrdinalIgnoreCase) || name.Contains("flux.3", StringComparison.OrdinalIgnoreCase)
            || name.Contains("flux-3", StringComparison.OrdinalIgnoreCase) || name.Contains("flux_3", StringComparison.OrdinalIgnoreCase);
    }

    private static int RunFlux3(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (Flux3KleinPipeline.SizeError(s.Width, s.Height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath ?? s.TextEncoderPath, s.VaePath, modelPath, "Qwen3-VL-4B-Instruct-Q4_K_M.gguf", "flux2-vae.safetensors", out string encoder, out string vae))
            return 1;
        bool turbo = !string.IsNullOrWhiteSpace(s.TurboPath), quick;
        if (turbo && !File.Exists(s.TurboPath)) return Fail($"--turbo file not found: {s.TurboPath}");
        try
        {
            quick = Flux3KleinPipeline.IsQuickModel(modelPath);
        }
        catch (Exception ex)
        {
            return Fail(ex.Message);
        }
        int steps = s.Steps > 0 ? s.Steps : turbo ? 8 : quick ? Flux3KleinPipeline.QuickSteps : Flux3KleinPipeline.SlowSteps;
        if (turbo && Flux3KleinPipeline.TurboError(quick, steps) is { } turboError) return Fail(turboError);

        // The quick model and the turbo add-on both run without guidance.
        bool guided = !quick && !turbo;
        float guidance = !guided ? -1f : s.CfgScale >= 0 ? s.CfgScale : Flux3KleinPipeline.SlowGuidance;
        NoteUnusedGuidance(s, guided ? guidance : null, turbo ? "The turbo add-on" : "The quick model");
        string kind = turbo ? $"slow model with the turbo add-on {Path.GetFileName(s.TurboPath)}" : quick ? "quick" : "slow";
        PrintHeader(s, $"FLUX.3 Klein {kind} (transformer + Qwen3-VL 4B + FLUX.2 decoder)", modelPath,
            $"{s.Width}×{s.Height}  steps={steps}{(guidance > 1 ? $"  guidance={guidance:0.0#}" : "")}", output);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => Flux3KleinPipeline.Load(modelPath, encoder, vae, gpu, turboPath: turbo ? s.TurboPath : null),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps: steps, guidance: guidance, negativePrompt: s.NegativePrompt));
    }
}
