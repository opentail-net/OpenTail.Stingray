using OpenTail.Stingray.Diffusion.MiniMaxH3Image;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsH3Image(string path) => H3ImagePipeline.IsH3ImageFile(path);

    private static int RunH3Image(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        if (H3ImagePipeline.SizeError(s.Width, s.Height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, H3ImagePipeline.Parts(modelPath), out string encoder, out string vae))
            return 1;
        if (H3ImagePipeline.Connector(modelPath) is not { } connector)
            return Fail($"MiniMax-H3-Image needs P-H3's text connector beside the model, as {H3ImagePipeline.ConnectorName}.");

        int steps = s.Steps > 0 ? s.Steps : H3ImageModel.DefaultSteps;
        NoteUnusedGuidance(s, guidance: null, "MiniMax-H3-Image");
        PrintHeader(s, "MiniMax-H3-Image (50-layer DiT + Qwen3-VL 4B)", modelPath, $"{s.Width}×{s.Height}  steps={steps}", output);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => H3ImagePipeline.Load(modelPath, encoder, connector, vae, gpu),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, s.Width, s.Height, s.Seed, output, progress, upscaler, s.UpscaleBlend, status, steps));
    }
}
