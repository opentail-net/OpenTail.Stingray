using System.Text.RegularExpressions;
using OpenTail.Stingray.Diffusion.Flux2;

namespace OpenTail.Stingray.Diffusion.MossImage;

/// <summary>
/// MOSS-Image, text to picture, on the processor or with the transformer's blocks and the decoder on a graphics device, in guided Euler steps, with FLUX.2's decoder.
/// The models are loaded one after another, so the prompt reader is gone before the transformer is read.
/// </summary>
public sealed partial class MossImagePipeline : IDiffusionPipeline
{
    public const int DefaultSteps = 20;

    /// <summary>With the add-on that is made for few steps, and without guidance.</summary>
    public const int TurboSteps = 8;
    public const float DefaultGuidance = 3f;

    /// <summary>How far the noise levels are pushed towards noise.</summary>
    private const float Shift = 5f;

    /// <summary>Image pixels per token: the decoder's 8 times the 2 that make one token.</summary>
    private const int PixelsPerToken = 16;

    private readonly string _transformerPath, _readerPath, _vaePath;
    private readonly IComputeBackend? _device;
    private readonly IReadOnlyList<LoraFile> _loras;

    private MossImagePipeline(string transformerPath, string readerPath, string vaePath, IComputeBackend? device, IReadOnlyList<LoraFile> loras) =>
        (_transformerPath, _readerPath, _vaePath, _device, _loras) = (transformerPath, readerPath, vaePath, device, loras);

    /// <summary>MOSS-Image by its file name.</summary>
    public static bool IsMossImageFile(string path) => FileName().IsMatch(Path.GetFileName(path));

    [GeneratedRegex("moss[-_ ]?image", RegexOptions.IgnoreCase)]
    private static partial Regex FileName();

    /// <summary>The prompt reader and the picture decoder this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ["Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B*.gguf"], "flux2-vae.safetensors");

    /// <summary>The add-on for 8 steps where the download guide puts it, or null.</summary>
    public static string? TurboBeside(string modelPath) => ModelFiles.InFolder(modelPath, "8-steps", "lora.safetensors");

    /// <param name="readerPath">Qwen3.5 9B.</param>
    /// <param name="vaePath">FLUX.2's decoder.</param>
    /// <param name="loras">Add-ons for the transformer.</param>
    public static MossImagePipeline Load(string transformerPath, string readerPath, string vaePath, IComputeBackend? device = null, IReadOnlyList<LoraFile>? loras = null)
    {
        foreach (var path in new[] { transformerPath, readerPath, vaePath })
            if (!File.Exists(path)) throw new FileNotFoundException($"MOSS-Image: file not found: {path}", path);
        return new MossImagePipeline(transformerPath, readerPath, vaePath, device, loras ?? []);
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % PixelsPerToken == 0 && height % PixelsPerToken == 0
            ? null
            : $"MOSS-Image needs a width and height divisible by {PixelsPerToken} (got {width}x{height}).";

    /// <param name="steps">0 or less means 20.</param>
    /// <param name="guidance">Above 1, every step also reads <paramref name="negativePrompt"/> (or an empty one). Negative means 3.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null,
        int steps = 0, float guidance = -1f, string? negativePrompt = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        int h = height / PixelsPerToken, w = width / PixelsPerToken;
        float scale = guidance >= 0f ? guidance : DefaultGuidance;
        bool guided = scale > 1f;

        using var ahead = ModelReadAhead.Start((_readerPath, null), (_transformerPath, null), (_vaePath, null));
        status?.Invoke("Encoding the prompt");
        var states = MossImageTextConditioning.Encode(_readerPath, guided ? [prompt, negativePrompt ?? ""] : [prompt]);

        float[] latent;
        status?.Invoke("Loading the transformer");
        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new MossImageModel(weights, _device, _loras))
        {
            // The prompt's part of the transformer does not change between steps.
            var contexts = Array.ConvertAll(states, model.ProjectText);
            latent = EulerFlowScheduler.SampleNoise(model.Channels * h * w, seed);
            status?.Invoke(DiffusionBackendResolver.Denoising(_device, model.RunsOnDevice));
            latent = EulerFlowScheduler.Linear(steps > 0 ? steps : DefaultSteps, Shift).Denoise(latent, (x, sigma) =>
            {
                var velocity = model.Forward(x, h, w, sigma, contexts[0]);
                if (guided) DiffusionOps.Guide(velocity, model.Forward(x, h, w, sigma, contexts[1], MossImageModel.GuidanceSkips), scale);
                return velocity;
            }, progress);
        }

        status?.Invoke("Decoding");
        float[] pixels;
        using (var weights = SafetensorsLoader.Open(_vaePath))
            pixels = Flux2Vae.DecodeTokens(weights, latent, h, w, _device);
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
    }

    /// <summary>The request's guidance of 1 means nobody set it, so the model's own default applies.</summary>
    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress, request.Upscaler, request.UpscaleBlend, request.StatusCallback,
            request.Steps, request.Guidance == 1f ? -1f : request.Guidance, request.NegativePrompt);

    public void Dispose() { }
}
