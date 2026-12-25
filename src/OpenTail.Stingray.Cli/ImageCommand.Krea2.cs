using OpenTail.Stingray.Diffusion.Krea2;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsKrea2(string path) => Krea2Pipeline.IsKrea2File(path);

    private static int RunKrea2(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (Krea2Pipeline.SizeError(s.Width, s.Height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, Krea2Pipeline.Parts(modelPath), out string encoder, out string vae))
            return 1;

        bool raw = Krea2Pipeline.IsRawFile(modelPath);
        int steps = s.Steps > 0 ? s.Steps : raw ? Krea2Pipeline.RawSteps : Krea2Pipeline.DefaultSteps;
        float guidance = raw ? (s.CfgScale >= 0 ? s.CfgScale : Krea2Pipeline.RawGuidance) : -1f;
        NoteUnusedGuidance(s, raw ? guidance : null);
        string guidanceText = raw ? $"  guidance={(guidance > 1 ? $"{guidance:0.0#}" : "none")}" : "";
        PrintHeader(s, $"Krea-2 {(raw ? "Raw" : "Turbo")} (DiT + Qwen3-VL 4B)", modelPath, $"{s.Width}×{s.Height}  steps={steps}{guidanceText}", output);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => Krea2Pipeline.Load(modelPath, encoder, vae, gpu, LorasOf(s)),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps: steps, guidance: guidance, negativePrompt: s.NegativePrompt));
    }
}
