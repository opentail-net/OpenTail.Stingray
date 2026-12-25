using System.Globalization;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Diffusion.QwenImage21;

namespace OpenTail.Stingray.Diffusion.Ideogram;

/// <summary>
/// Ideogram 4.6, text to picture and changing pictures with words, on the processor or with the transformer's blocks and the converter on a graphics device: Euler steps without
/// guidance, with FLUX.2's converter. The models are loaded one after another, so the prompt reader is gone before the transformer is read.
/// </summary>
public sealed partial class IdeogramPipeline : IDiffusionPipeline
{
    public const int DefaultSteps = 12;

    /// <summary>Image pixels per token: the converter's 8 times the 2 that make one token. A given picture's tokens are twice as large.</summary>
    private const int PixelsPerToken = 16, PixelsPerGivenToken = 2 * PixelsPerToken;

    private readonly string _transformerPath, _readerPath, _vaePath;
    private readonly IComputeBackend? _device;
    private readonly IReadOnlyList<LoraFile> _loras;

    private IdeogramPipeline(string transformerPath, string readerPath, string vaePath, IComputeBackend? device, IReadOnlyList<LoraFile> loras) =>
        (_transformerPath, _readerPath, _vaePath, _device, _loras) = (transformerPath, readerPath, vaePath, device, loras);

    /// <summary>Ideogram 4 by its file name.</summary>
    public static bool IsIdeogramFile(string path) => FileName().IsMatch(Path.GetFileName(path));

    [GeneratedRegex("ideogram[-_ ]?v?4", RegexOptions.IgnoreCase)]
    private static partial Regex FileName();

    /// <summary>The steps an add-on for fewer steps was made for, by its file name ("...-3steps-..."), or 4 where the name does not say.</summary>
    public static int TurboSteps(string addOnPath) =>
        StepsInName().Match(Path.GetFileName(addOnPath)) is { Success: true } match ? int.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture) : 4;

    [GeneratedRegex(@"(?<!\d)([1-9]\d?)[-_ ]?steps?(?![a-z])", RegexOptions.IgnoreCase)]
    private static partial Regex StepsInName();

    /// <summary>The prompt reader and the converter this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ModelFiles.Reader8B, "flux2-vae.safetensors");

    /// <summary>The add-on for 2 steps, else the one for 3, where the download guide puts them, or null.</summary>
    public static string? TurboBeside(string modelPath) => ModelFiles.InFolder(modelPath, "2-steps", "*2steps*.safetensors") ?? ModelFiles.InFolder(modelPath, "3-steps", "*3steps*.safetensors");

    /// <param name="readerPath">Qwen3-VL 8B.</param>
    /// <param name="vaePath">FLUX.2's converter.</param>
    /// <param name="loras">Add-ons for the transformer.</param>
    public static IdeogramPipeline Load(string transformerPath, string readerPath, string vaePath, IComputeBackend? device = null, IReadOnlyList<LoraFile>? loras = null)
    {
        foreach (var path in new[] { transformerPath, readerPath, vaePath })
            if (!File.Exists(path)) throw new FileNotFoundException($"Ideogram 4.6: file not found: {path}", path);
        return new IdeogramPipeline(transformerPath, readerPath, vaePath, device, loras ?? []);
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    /// <param name="withPictures">Whether pictures are given, which need coarser steps.</param>
    public static string? SizeError(int width, int height, bool withPictures = false)
    {
        int step = withPictures ? PixelsPerGivenToken : PixelsPerToken;
        return width >= 256 && height >= 256 && width % step == 0 && height % step == 0
            ? null
            : $"Ideogram 4.6 needs a width and height of at least 256, divisible by {step}{(withPictures ? " when it changes a picture" : "")} (got {width}x{height}).";
    }

    /// <summary>
    /// The noise level each step starts from, then 0: equal parts of a bell curve over the logarithm of signal to noise, whose middle moves towards noise for larger pictures.
    /// </summary>
    public static float[] Sigmas(int steps, int width, int height)
    {
        const double middle = 1.25, spread = 2.25, perSize = 0.25, least = -7.5, most = 9;
        double mean = middle + perSize * Math.Log(width * (double)height / (512 * 512));
        var levels = new float[steps + 1];
        for (int i = 0; i < steps; i++)
        {
            double logit = i == 0 ? most : Math.Clamp(mean + spread * NormalQuantile(1 - (double)i / steps), least, most);
            levels[i] = (float)(1 / (1 + Math.Exp(-logit)));
        }
        return levels;
    }

    /// <summary>The value below which a standard normal number lies with probability <paramref name="p"/>, between 0 and 1.</summary>
    internal static double NormalQuantile(double p)
    {
        // Halving is exact enough to the last digit in 60 rounds, and is done a dozen times per picture.
        double low = -10, high = 10;
        for (int round = 0; round < 60; round++)
        {
            double middle = (low + high) / 2;
            if (NormalShare(middle) < p) low = middle; else high = middle;
        }
        return (low + high) / 2;
    }

    /// <summary>The share of a standard normal distribution below <paramref name="x"/>.</summary>
    private static double NormalShare(double x)
    {
        // The series around 0 converges for every x used here; its terms shrink once 2n exceeds x squared.
        if (x < -8) return 0;
        if (x > 8) return 1;
        double term = x, sum = x;
        for (int n = 1; Math.Abs(term) > 1e-17 * Math.Abs(sum) && n < 400; n++) sum += term *= x * x / (2 * n + 1);
        return 0.5 + sum * Math.Exp(-x * x / 2) / Math.Sqrt(2 * Math.PI);
    }

    /// <param name="steps">0 or less means 12.</param>
    /// <param name="pictures">Pictures to change or to go by, red, green, blue in 0..1 [3, height, width], of the size to draw.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null, int steps = 0, IReadOnlyList<float[]>? pictures = null)
    {
        pictures ??= [];
        if (SizeError(width, height, pictures.Count > 0) is { } error) throw new ArgumentException(error);
        int h = height / PixelsPerToken, w = width / PixelsPerToken;

        using var ahead = ModelReadAhead.Start((_readerPath, null), (_transformerPath, null), (_vaePath, null));
        IdeogramModel.GivenPicture[] given = [];
        if (pictures.Count > 0)
        {
            status?.Invoke("Preparing the picture");
            using var file = SafetensorsLoader.Open(_vaePath);
            given = Array.ConvertAll(Flux2Vae.EncodeTokens(file, pictures, height, width, _device),
                tokens => new IdeogramModel.GivenPicture(IdeogramLatent.Grouped(IdeogramLatent.FromFlux2(tokens), h, w), h / 2, w / 2));
        }
        status?.Invoke("Encoding the prompt");
        var states = IdeogramTextConditioning.Encode(_readerPath, prompt, given.Length > 0);

        float[] latent;
        status?.Invoke("Loading the transformer");
        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new IdeogramModel(weights, _device, _loras))
        {
            // Neither the prompt's rows nor the given pictures' change between steps.
            float[] context = model.ProjectText(states), givenRows = model.ProjectGiven(given);
            latent = EulerFlowScheduler.SampleNoise(IdeogramLatent.Channels * h * w, QwenImage21Pipeline.NoiseSeed(seed, pictures));
            status?.Invoke(DiffusionBackendResolver.Denoising(_device, model.RunsOnDevice));
            latent = EulerFlowScheduler.FromLevels(Sigmas(steps > 0 ? steps : DefaultSteps, width, height))
                .Denoise(latent, (x, sigma) => model.Forward(x, h, w, sigma, context, given, givenRows), progress);
        }

        status?.Invoke("Decoding");
        float[] pixels;
        using (var weights = SafetensorsLoader.Open(_vaePath))
            pixels = Flux2Vae.DecodeTokens(weights, IdeogramLatent.ToFlux2(latent), h, w, _device);
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
    }

    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress, request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps);

    public void Dispose() { }
}
