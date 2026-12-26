using OpenTail.Stingray.Diffusion.Chroma;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsChroma(string path) => ChromaPipeline.IsChromaFile(path);

    private static int RunChroma(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (ChromaPipeline.SizeError(s.Width, s.Height) is { } sizeError) return Fail(sizeError);
        var parts = ChromaPipeline.Parts(modelPath);
        var kind = ChromaPipeline.KindOf(modelPath);
        string? t5 = s.T5XXLPath ?? parts[0].Path, tokenizer = s.T5TokenizerPath ?? parts[1].Path, vae = kind == ChromaKind.Radiance ? null : s.VaePath ?? parts[2].Path;
        if (!RequireFile(t5, "--t5xxl", parts[0].Needed) || !RequireFile(tokenizer, "--t5-tokenizer", parts[1].Needed) || kind != ChromaKind.Radiance && !RequireFile(vae, "--vae", parts[2].Needed))
            return 1;

        var defaults = ChromaPipeline.DefaultsOf(kind);
        int steps = s.Steps > 0 ? s.Steps : defaults.Steps;
        float guidance = s.CfgScale >= 0 ? s.CfgScale : defaults.Guidance;
        NoteUnusedGuidance(s, guidance);
        PrintHeader(s, $"{ChromaPipeline.NameOf(kind)} ({(kind == ChromaKind.Radiance ? "DiT on pixels" : "DiT")} + T5-XXL)", modelPath,
            $"{s.Width}×{s.Height}  steps={steps}  guidance={(guidance > 1 ? $"{guidance:0.0#}" : "none")}", output);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => ChromaPipeline.Load(modelPath, t5!, tokenizer!, vae, gpu),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, guidance, string.IsNullOrWhiteSpace(s.NegativePrompt) ? null : s.NegativePrompt));
    }
}
