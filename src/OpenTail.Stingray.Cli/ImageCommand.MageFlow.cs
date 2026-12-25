using OpenTail.Stingray.Diffusion.MageFlow;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    internal static bool IsMageFlow(string path) => MageFlowPipeline.IsMageFlowFile(path);

    private static int RunMageFlow(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int width = s.Width, height = s.Height;
        if (!TryLoadPictures(s, ref width, ref height, out float[][] pictures)) return 1;
        bool edits = MageFlowPipeline.IsEditFile(modelPath);
        if (edits && pictures.Length == 0) return Fail("Mage-Flow Edit Turbo changes a picture: give it one with --init-image <path>.");
        if (MageFlowPipeline.SizeError(width, height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, MageFlowPipeline.Parts(modelPath), out string encoder, out string vae))
            return 1;
        string? eye = null;
        if (edits && !FindEye(s, encoder, "mmproj-Qwen3VL-4B-Instruct-F16.gguf", out eye)) return 1;

        int steps = s.Steps > 0 ? s.Steps : MageFlowPipeline.DefaultSteps;
        NoteUnusedGuidance(s, guidance: null);
        PrintHeader(s, $"Mage-Flow {(edits ? "Edit " : "")}Turbo (12-layer DiT + Qwen3-VL 4B)", modelPath, $"{width}×{height}  steps={steps}", output,
            pictures.Length == 0 ? null : string.Join(", ", s.InitImagePaths!));
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => MageFlowPipeline.Load(modelPath, encoder, vae, gpu, eye),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, pictures.Length == 0 ? null : pictures));
    }
}
