using OpenTail.Stingray.Diffusion.MiniMaxH3Image;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsH3Image(string path) => H3ImagePipeline.IsH3ImageFile(path);

    private static int RunH3Image(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int width = s.Width, height = s.Height;
        if (!TryLoadPictures(s, ref width, ref height, out float[][] pictures)) return 1;
        if (H3ImagePipeline.SizeError(width, height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, H3ImagePipeline.Parts(modelPath), out string encoder, out string vae))
            return 1;
        if (H3ImagePipeline.Connector(modelPath) is not { } connector)
            return Fail($"MiniMax-H3-Image needs P-H3's text connector beside the model, as {H3ImagePipeline.ConnectorName}.");
        string? eye = null;
        if (pictures.Length > 0 && !FindEye(s, encoder, "mmproj-Qwen3VL-4B-Instruct-F16.gguf", out eye)) return 1;

        int steps = s.Steps > 0 ? s.Steps : H3ImageModel.DefaultSteps;
        NoteUnusedGuidance(s, guidance: null, "MiniMax-H3-Image");
        PrintHeader(s, "MiniMax-H3-Image (50-layer DiT + Qwen3-VL 4B)", modelPath, $"{width}×{height}  steps={steps}", output,
            pictures.Length == 0 ? null : string.Join(", ", s.InitImagePaths!));
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => H3ImagePipeline.Load(modelPath, encoder, connector, vae, gpu, eye),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, pictures.Length == 0 ? null : pictures));
    }
}
