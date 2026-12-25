using System.Text.RegularExpressions;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.MiniMaxH3Image;

/// <summary>
/// MiniMax-H3-Image, which draws from words or changes given pictures, on the processor or with the blocks of its transformer and its converter on a graphics device, in six Euler steps without guidance.
/// The models are loaded one after another, so the prompt reader is gone before the transformer is read.
/// </summary>
public sealed partial class H3ImagePipeline : IDiffusionPipeline
{
    private const int PixelsPerToken = H3ImageDecoder.PixelsPerCell * H3ImageParams.PatchSize;

    private readonly string _transformerPath, _encoderPath, _connectorPath, _vaePath;
    private readonly string? _eyePath;
    private readonly IComputeBackend? _device;

    private H3ImagePipeline(string transformerPath, string encoderPath, string connectorPath, string vaePath, IComputeBackend? device, string? eyePath) =>
        (_transformerPath, _encoderPath, _connectorPath, _vaePath, _device, _eyePath) = (transformerPath, encoderPath, connectorPath, vaePath, device, eyePath);

    /// <summary>MiniMax-H3-Image by its file name. MiniMax H3 without "image" is the one for video.</summary>
    public static bool IsH3ImageFile(string path) => FileName().IsMatch(Path.GetFileName(path));

    [GeneratedRegex("minimax[-_ ]?h3[-_ ]?image", RegexOptions.IgnoreCase)]
    private static partial Regex FileName();

    /// <summary>The prompt reader and the picture decoder this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ModelFiles.Reader4B, "minimax_h3_image_vae_fp16.safetensors");

    /// <summary>P-H3's text connector, under the name its page gives it.</summary>
    public static readonly string ConnectorName = Path.Combine("p-h3-text-connector", "diffusion_pytorch_model.safetensors");

    /// <summary>The connector beside the model, or null.</summary>
    public static string? Connector(string modelPath) => ModelFiles.Beside(modelPath, ConnectorName);

    /// <summary><see cref="Parts"/> and the connector.</summary>
    public static (string Needed, string? Path)[] AllParts(string modelPath) => [.. Parts(modelPath), ($"{ConnectorName.Replace('\\', '/')} (P-H3's text connector)", Connector(modelPath))];

    /// <param name="encoderPath">Qwen3-VL 4B.</param>
    /// <param name="connectorPath">P-H3's text connector, which that reader needs.</param>
    /// <param name="eyePath">That reader's mmproj file, which changing a picture needs.</param>
    public static H3ImagePipeline Load(string transformerPath, string encoderPath, string connectorPath, string vaePath, IComputeBackend? device = null, string? eyePath = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, connectorPath, vaePath, eyePath })
            if (path is not null && !File.Exists(path)) throw new FileNotFoundException($"MiniMax-H3-Image: file not found: {path}", path);
        return new H3ImagePipeline(transformerPath, encoderPath, connectorPath, vaePath, device, eyePath);
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % PixelsPerToken == 0 && height % PixelsPerToken == 0
            ? null
            : $"MiniMax-H3-Image needs a width and height divisible by {PixelsPerToken} (got {width}x{height}).";

    /// <param name="steps">0 or less means six, which the model is made for.</param>
    /// <param name="pictures">Pictures to change or to go by, red, green, blue in 0..1 [3, height, width], of the size to draw. The prompt calls the first one Picture 1.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null, int steps = 0,
        IReadOnlyList<float[]>? pictures = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        pictures ??= [];
        if (pictures.Count > 0 && _eyePath is null) throw new InvalidOperationException("MiniMax-H3-Image needs the prompt reader's mmproj file to change a picture.");
        int h = height / H3ImageDecoder.PixelsPerCell, w = width / H3ImageDecoder.PixelsPerCell;
        float[] sigmas = H3ImageModel.Sigmas(steps > 0 ? steps : H3ImageModel.DefaultSteps);

        using var ahead = ModelReadAhead.Start((_encoderPath, null), (_connectorPath, null), (_transformerPath, null), (_vaePath, null));
        QwenImage21Sight[] sights = [];
        H3ImageModel.GivenPicture[] given = [];
        if (pictures.Count > 0)
        {
            status?.Invoke("Looking at the picture");
            sights = QwenImage21TextConditioning.Look(_eyePath!, pictures, width, height);
            status?.Invoke("Preparing the picture");
            using var file = SafetensorsLoader.Open(_vaePath);
            var encoder = new H3ImageEncoder(file);
            given = [.. pictures.Select(picture => new H3ImageModel.GivenPicture(encoder.Encode(picture, h, w), h, w))];
        }
        status?.Invoke("Encoding the prompt");
        var (states, seen) = H3ImageTextConditioning.Encode(_encoderPath, _connectorPath, prompt, sights);
        DiffusionParityHooks.DumpToFile("STINGRAY_H3IMAGE_DUMP_COND_PATH", states);

        float[] latent;
        status?.Invoke("Loading the transformer");
        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new H3ImageModel(weights, _device))
        {
            latent = EulerFlowScheduler.SampleNoise(H3ImageDecoder.LatentChannels * h * w, QwenImage21Pipeline.NoiseSeed(seed, pictures));
            DiffusionParityHooks.TryLoadNoise("STINGRAY_H3IMAGE_INJECT_NOISE_PATH", latent);

            // The prompt's part of the transformer does not change between steps.
            var context = model.ProjectText(states);
            status?.Invoke(model.RunsOnDevice ? $"Denoising on {_device!.Name}"
                : _device is null ? "Denoising" : $"Denoising on the processor, as the transformer does not fit on {_device.Name}");
            for (int step = 0; step < sigmas.Length - 1; step++)
            {
                var velocity = model.Forward(latent, h, w, sigmas[step], sigmas[step + 1], context, given, seen);
                float delta = sigmas[step + 1] - sigmas[step];
                for (int i = 0; i < latent.Length; i++) latent[i] += delta * velocity[i];
                progress?.Invoke(step + 1, sigmas.Length - 1);
            }
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_H3IMAGE_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var weights = SafetensorsLoader.Open(_vaePath))
        using (var decoder = new H3ImageDecoder(weights, _device))
            pixels = decoder.Decode(latent, h, w);
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
    }

    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress, request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps);

    public void Dispose() { }
}
