using System.Text.RegularExpressions;
using OpenTail.Stingray.Diffusion.QwenImage;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.MageFlow;

/// <summary>
/// Microsoft's Mage-Flow Turbo, text to picture, and Edit Turbo, which changes given pictures as the words ask, on the processor or with the transformer's blocks on a graphics device: twelve of Qwen-Image's blocks over one token
/// for each 16x16 pixels, in four Euler steps without guidance. The three models are loaded one after another, so the prompt reader is gone before the transformer is read.
/// </summary>
/// <remarks>References: ComfyUI ldm/mage_flow and text_encoders/mage_flow.py, and stable-diffusion.cpp mage_flow.hpp.</remarks>
public sealed partial class MageFlowPipeline : IDiffusionPipeline
{
    public const int DefaultSteps = 4;

    private readonly string _transformerPath, _encoderPath, _vaePath;
    private readonly string? _eyePath;
    private readonly IComputeBackend? _device;

    private MageFlowPipeline(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device, string? eyePath) =>
        (_transformerPath, _encoderPath, _vaePath, _device, _eyePath) = (transformerPath, encoderPath, vaePath, device, eyePath);

    /// <summary>Mage-Flow by its file name, with "mage" as a word of its own ("image" holds it too); its tensors are named like the first Qwen-Image's.</summary>
    public static bool IsMageFlowFile(string path) => FileName().IsMatch(Path.GetFileName(path));

    [GeneratedRegex("(?<![a-z])mage[-_ ]?flow", RegexOptions.IgnoreCase)]
    private static partial Regex FileName();

    /// <summary>The prompt reader and the picture decoder this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ModelFiles.Reader4B, "mage_flow_vae_bf16.safetensors");

    /// <summary>Whether a file is Edit Turbo, which its name tells: the tensors are named and shaped alike.</summary>
    public static bool IsEditFile(string path) => Path.GetFileName(path).Contains("edit", StringComparison.OrdinalIgnoreCase);

    /// <param name="eyePath">The prompt encoder's mmproj file, only read to change given pictures.</param>
    public static MageFlowPipeline Load(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device = null, string? eyePath = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, vaePath, eyePath })
            if (path is not null && !File.Exists(path)) throw new FileNotFoundException($"Mage-Flow: file not found: {path}", path);
        return new MageFlowPipeline(transformerPath, encoderPath, vaePath, device, eyePath);
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % MageVae.PixelsPerCell == 0 && height % MageVae.PixelsPerCell == 0
            ? null
            : $"Mage-Flow needs a width and height divisible by {MageVae.PixelsPerCell} (got {width}x{height}).";

    /// <summary>The noise levels: evenly spaced from 1 to 1/steps, shifted by 6, then 0.</summary>
    internal static EulerFlowScheduler Schedule(int steps = DefaultSteps) => EulerFlowScheduler.Linear(steps, shift: 6f);

    /// <param name="steps">0 or less means four.</param>
    /// <param name="pictures">Pictures to change or use as the prompt says: red, green, blue in 0..1 [3, height, width], as large as the result.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null, int steps = 0, IReadOnlyList<float[]>? pictures = null)
    {
        pictures ??= [];
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        if (pictures.Any(p => p.Length != 3 * width * height)) throw new ArgumentException($"A given picture must be {width}x{height}, like the result.", nameof(pictures));
        if (pictures.Count > 0 && _eyePath is null) throw new InvalidOperationException("Mage-Flow needs the prompt encoder's mmproj file to change a picture.");
        int h = height / MageVae.PixelsPerCell, w = width / MageVae.PixelsPerCell;

        using var ahead = ModelReadAhead.Start((_encoderPath, null), (_transformerPath, null), (_vaePath, null));
        QwenImage21Sight[] sights = [];
        QwenImageModel.GivenPicture[] given = [];
        if (pictures.Count > 0)
        {
            status?.Invoke("Looking at the picture");
            sights = MageFlowTextConditioning.Look(_eyePath!, pictures, width, height);
            status?.Invoke("Preparing the picture");
            using var file = SafetensorsLoader.Open(_vaePath);
            var encoder = new MageVae(file);
            given = [.. pictures.Select(picture => new QwenImageModel.GivenPicture(encoder.Encode(picture, h, w), h, w))];
        }
        status?.Invoke("Encoding the prompt");
        var states = MageFlowTextConditioning.Encode(_encoderPath, prompt, sights);
        DiffusionParityHooks.DumpToFile("STINGRAY_MAGEFLOW_DUMP_COND_PATH", states);

        var latent = EulerFlowScheduler.SampleNoise(MageVae.Channels * h * w, QwenImage21Pipeline.NoiseSeed(seed, pictures));
        DiffusionParityHooks.TryLoadNoise("STINGRAY_MAGEFLOW_INJECT_NOISE_PATH", latent);
        status?.Invoke("Loading the transformer");
        Task<float[]> decoding;
        using (var weights = SafetensorsLoader.Open(_transformerPath))
        using (var model = new QwenImageModel(weights, backend: _device, shape: QwenImageParams.MageFlow))
        {
            status?.Invoke(_device is null ? "Denoising" : $"Denoising on {_device.Name}");
            latent = Schedule(steps > 0 ? steps : DefaultSteps).Denoise(latent, (x, sigma) => model.Forward(x, sigma * 1000f, states, h, w, given: given), progress);
            DiffusionParityHooks.DumpToFile("STINGRAY_MAGEFLOW_DUMP_LATENT_PATH", latent);
            status?.Invoke("Decoding");
            // Begun here because giving back the transformer's memory takes longer than decoding (1.5 s on a Radeon 5700G). The decoder does not use the device.
            decoding = Task.Run(() =>
            {
                using var file = SafetensorsLoader.Open(_vaePath);
                return new MageVae(file).Decode(latent, h, w);
            });
        }
        PictureOutput.Save(outputPath, decoding.GetAwaiter().GetResult(), width, height, upscaler, upscaleBlend);
    }

    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress,
            request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps);

    public void Dispose() { }
}
