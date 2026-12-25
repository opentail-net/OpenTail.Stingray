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
        int steps = s.Steps > 0 ? s.Steps : MossImagePipeline.DefaultSteps;
        float guidance = s.CfgScale >= 0 ? s.CfgScale : MossImagePipeline.DefaultGuidance;
        NoteUnusedGuidance(s, guidance, "MOSS-Image");
        PrintHeader(s, "MOSS-Image (42-layer transformer + Qwen3.5 9B + FLUX.2 decoder)", modelPath,
            $"{s.Width}×{s.Height}  steps={steps}{(guidance > 1 ? $"  guidance={guidance:0.0#}" : "")}", output);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => MossImagePipeline.Load(modelPath, reader, vae, gpu, LorasOf(s)),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, guidance, s.NegativePrompt));
    }
}
