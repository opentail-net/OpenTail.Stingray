using OpenTail.Stingray.Diffusion.Flux2;
using OpenTail.Stingray.Diffusion.Krea2;

namespace OpenTail.Stingray.Diffusion.Flux3Klein;

/// <summary>
/// FLUX.3 Klein, text to picture, on the processor or with the transformer's blocks on a graphics device, in Euler steps on the
/// noise levels of the flow map, with the FLUX.2 decoder. The quick model (flow map) takes 16 steps and no guidance; the slow one takes
/// 50 steps and guidance 4. The text encoder, the transformer and the decoder are loaded one after another, so each is gone before the next.
/// </summary>
public sealed class Flux3KleinPipeline : IDiffusionPipeline
{
    /// <summary>The quick model's steps, as the makers' example runs them.</summary>
    public const int QuickSteps = 16;

    /// <summary>The slow model's steps.</summary>
    public const int SlowSteps = 50;

    /// <summary>The slow model's guidance: the velocity moves this many times as far from the empty prompt's as the prompt's does.</summary>
    public const float SlowGuidance = 4f;

    /// <summary>Image pixels per latent token: the VAE's 8 times the patch's 2.</summary>
    private const int PixelsPerToken = 16;

    private readonly string _transformerPath, _encoderPath, _vaePath;
    private readonly string? _turboPath;
    private readonly IComputeBackend? _device;

    /// <summary>Whether the transformer has the flow map (the quick model).</summary>
    public bool IsQuick { get; }

    private Flux3KleinPipeline(string transformerPath, string encoderPath, string vaePath, bool quick, IComputeBackend? device, string? turboPath)
    {
        (_transformerPath, _encoderPath, _vaePath, IsQuick, _device, _turboPath) = (transformerPath, encoderPath, vaePath, quick, device, turboPath);
    }

    /// <summary>
    /// Checks the files and reads, from the transformer's tensor names, whether it is the quick model. The transformer must be a GGUF.
    /// </summary>
    /// <param name="turboPath">The turbo add-on, for the slow model only. Its steps are 8 unless asked, and only 8 and 4 are allowed.</param>
    public static Flux3KleinPipeline Load(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device = null, string? turboPath = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, vaePath, turboPath })
            if (path is not null && !File.Exists(path)) throw new FileNotFoundException($"FLUX.3 Klein: file not found: {path}", path);
        bool quick = IsQuickModel(transformerPath);
        if (turboPath is not null && TurboError(quick, 8) is { } error) throw new NotSupportedException(error);
        return new Flux3KleinPipeline(transformerPath, encoderPath, vaePath, quick, device, turboPath);
    }

    /// <summary>Why the turbo add-on can not run with this model and step count, or null.</summary>
    public static string? TurboError(bool quick, int steps) =>
        quick ? "The turbo add-on was made for the slow model; the quick model runs without it."
        : !Flux3KleinTurbo.IsStepCount(steps) ? $"The turbo add-on runs 8 or 4 steps, not {steps}."
        : null;

    /// <summary>FLUX.3 Klein by its file name: <c>flux3</c>, <c>flux.3</c>, <c>flux-3</c> or <c>flux_3</c>, in any case.</summary>
    public static bool IsFlux3File(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        return new[] { "flux3", "flux.3", "flux-3", "flux_3" }.Any(n => name.Contains(n, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>The prompt reader and the picture decoder this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ModelFiles.Reader4B, "flux2-vae.safetensors");

    /// <summary>Whether a transformer file has the flow map, which only the quick model has. Read from its tensor names, not its file name.</summary>
    public static bool IsQuickModel(string transformerPath)
    {
        try
        {
            using var weights = GgufWeightLoader.Open(transformerPath);
            if (!weights.Contains("single_blocks.0.q_proj.weight")) throw new InvalidDataException("the tensors of a FLUX.3 Klein transformer are not there");
            return weights.Contains("ref_time_in.in_layer.weight");
        }
        catch (Exception ex) when (ex is not FileNotFoundException)
        {
            throw new NotSupportedException($"FLUX.3 Klein runs from GGUF files only; {Path.GetFileName(transformerPath)} could not be read as one: {ex.Message}", ex);
        }
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    public static string? SizeError(int width, int height) =>
        width >= 64 && height >= 64 && width <= 4096 && height <= 4096 && width % PixelsPerToken == 0 && height % PixelsPerToken == 0
            ? null
            : $"FLUX.3 Klein needs a width and height that are multiples of {PixelsPerToken}, from 64 to 4096 (got {width}x{height}).";

    /// <summary>
    /// The noise levels: <paramref name="steps"/> + 1 values, t = 1 - i / steps mapped by 16 t / (1 + 15 t), the last one exactly 0.
    /// The transformer is given each level as its time, and the next one as its next time.
    /// </summary>
    public static float[] Levels(int steps)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        var levels = new float[steps + 1];
        for (int i = 0; i <= steps; i++)
        {
            double t = 1.0 - (double)i / steps;
            levels[i] = (float)(16.0 * t / (1.0 + 15.0 * t));
        }
        levels[steps] = 0f;
        return levels;
    }

    /// <param name="steps">0 or less means the model's default: 16 for the quick model, 50 for the slow one.</param>
    /// <param name="guidance">The slow model only: above 1, every step also reads <paramref name="negativePrompt"/> (or an empty one). Negative means 4.
    /// The quick model takes none and ignores it.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null,
        int steps = 0, float guidance = -1f, string? negativePrompt = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        int h = height / PixelsPerToken, w = width / PixelsPerToken;
        // With the turbo add-on: 8 steps unless asked, one pass a step, and the add-on's own levels.
        int count = steps > 0 ? steps : _turboPath is not null ? 8 : IsQuick ? QuickSteps : SlowSteps;
        if (_turboPath is not null && TurboError(IsQuick, count) is { } turboError) throw new ArgumentException(turboError);
        using var addOn = _turboPath is null ? null : Flux3KleinTurbo.Open(_turboPath);
        float[] levels = addOn is null ? Levels(count) : addOn.Levels(count);
        float scale = guidance >= 0f ? guidance : SlowGuidance;
        bool guided = addOn is null && !IsQuick && scale > 1f;

        using var ahead = ModelReadAhead.Start((_encoderPath, null), (_transformerPath, null), (_vaePath, null));
        status?.Invoke("Encoding the prompt");
        var texts = Flux3KleinTextConditioning.Encode(_encoderPath, guided ? new[] { prompt, negativePrompt ?? "" } : new[] { prompt });
        DiffusionParityHooks.DumpToFile("STINGRAY_FLUX3_DUMP_COND_PATH", texts[0].States);

        float[] latent;
        status?.Invoke("Loading the transformer");
        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new Flux3KleinModel(weights, device: _device, turbo: addOn))
        {
            if (texts[0].Width != model.Params.TextDim)
                throw new InvalidOperationException($"The text encoder gives {texts[0].Width} values per row (eight layers of {texts[0].Width / 8}); this transformer reads {model.Params.TextDim}.");
            latent = EulerFlowScheduler.SampleNoise(model.Params.Channels * h * w, seed);
            DiffusionParityHooks.TryLoadNoise("STINGRAY_FLUX3_INJECT_NOISE_PATH", latent);

            // The prompt's part of the transformer does not change between steps, so each prompt is projected once.
            var context = model.ProjectText(texts[0].States);
            var negative = guided ? model.ProjectText(texts[1].States) : null;
            status?.Invoke(DiffusionBackendResolver.Denoising(_device, model.RunsOnDevice));
            int step = 0;
            latent = EulerFlowScheduler.FromLevels(levels).Denoise(latent, (x, t) =>
            {
                var lastLayer = addOn?.LastLayer(count, step);
                float next = levels[++step];
                var velocity = model.Forward(x, h, w, t, next, context, lastLayer: lastLayer);
                if (negative is not null) DiffusionOps.Guide(velocity, model.Forward(x, h, w, t, next, negative), scale);
                return velocity;
            }, progress);
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_FLUX3_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var vaeWeights = SafetensorsLoader.Open(_vaePath))
            pixels = Flux2Vae.DecodeTokens(vaeWeights, latent, h, w, _device);
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
    }

    /// <summary>The request's guidance of 1 means nobody set it, so the model's own default applies.</summary>
    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress,
            request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps,
            request.Guidance == 1f ? -1f : request.Guidance, request.NegativePrompt);

    public void Dispose() { }
}
