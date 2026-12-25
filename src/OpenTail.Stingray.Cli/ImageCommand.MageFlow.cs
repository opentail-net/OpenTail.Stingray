using System.Text.RegularExpressions;
using OpenTail.Stingray.Diffusion.MageFlow;

namespace OpenTail.Stingray.Cli;

public sealed partial class ImageCommand
{
    /// <summary>Mage-Flow by its file name, with "mage" as a word of its own ("image" holds it too); its tensors are named like the first Qwen-Image's.</summary>
    internal static bool IsMageFlow(string path) => MageFlowName().IsMatch(Path.GetFileName(path));

    [GeneratedRegex("(?<![a-z])mage[-_ ]?flow", RegexOptions.IgnoreCase)]
    private static partial Regex MageFlowName();

    private static int RunMageFlow(Settings s, string modelPath, int deviceIndex, bool deviceNone)
    {
        string output = s.OutputPath ?? "output.png";
        int width = s.Width, height = s.Height;
        if (!TryLoadInitImage(s.InitImagePath, ref width, ref height, out float[]? picture)) return 1;
        bool edits = MageFlowPipeline.IsEditFile(modelPath);
        if (edits && picture is null) return Fail("Mage-Flow Edit Turbo changes a picture: give it one with --init-image <path>.");
        if (MageFlowPipeline.SizeError(width, height) is { } sizeError) return Fail(sizeError);
        if (!FindReaderAndDecoder(s.QwenEncoderPath, s.VaePath, modelPath, "Qwen3-VL-4B-Instruct-Q4_K_M.gguf", "mage_flow_vae_bf16.safetensors", out string encoder, out string vae))
            return 1;
        string? eye = null;
        if (edits && !FindEye(s, encoder, "mmproj-Qwen3VL-4B-Instruct-F16.gguf", out eye)) return 1;

        int steps = s.Steps > 0 ? s.Steps : MageFlowPipeline.DefaultSteps;
        NoteUnusedGuidance(s, guidance: null);
        PrintHeader(s, $"Mage-Flow {(edits ? "Edit " : "")}Turbo (12-layer DiT + Qwen3-VL 4B)", modelPath, $"{width}×{height}  steps={steps}", output,
            picture is null ? null : s.InitImagePath);
        return LoadAndDraw(s, output, deviceIndex, deviceNone, gpu => MageFlowPipeline.Load(modelPath, encoder, vae, gpu, eye),
            (pipeline, upscaler, progress, status) => pipeline.Generate(s.Prompt!, width, height, s.Seed, output,
                progress, upscaler, s.UpscaleBlend, status, steps, picture is null ? null : [picture]));
    }
}
