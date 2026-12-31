using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Diffusion.Krea2;

/// <summary>
/// Krea-2, text to picture, on the processor or with the transformer's blocks on a graphics device, in Euler steps, with the Qwen-Image (Wan 2.1) decoder.
/// Turbo: six steps and no guidance. Raw, the undistilled base: 52 steps and classifier-free guidance, with a shift that depends on the picture size.
/// The three models are loaded one after another, so the text encoder is gone before the transformer is read.
/// </summary>
public sealed partial class Krea2Pipeline : IDiffusionPipeline
{
    /// <summary>
    /// Krea uses 8. Six showed no loss over seven pictures (hands, faces, writing; 512x512, 2026-12-23) and take a quarter less time; four lose fine texture.
    /// </summary>
    public const int DefaultSteps = 6;

    /// <summary>Raw's default, as Krea's own script uses.</summary>
    public const int RawSteps = 52;

    /// <summary>
    /// Krea's README says 3.5, but Krea adds that many times (prompt minus empty) to the prompt's velocity. Every pipeline here starts from the empty
    /// one, where the same picture is 1 + 3.5, so 4.5.
    /// </summary>
    public const float RawGuidance = 4.5f;

    /// <summary>Image pixels per latent cell (8) times the patch (2).</summary>
    private const int PixelsPerToken = 16;

    [GeneratedRegex("[^A-Za-z]+")]
    private static partial Regex NonLetters();

    private readonly string _transformerPath, _encoderPath, _vaePath;
    private readonly IComputeBackend? _device;
    private readonly IReadOnlyList<LoraFile> _loras;

    /// <summary>Whether the file is Raw. Raw and Turbo have the same tensors (Raw's file has two more that are not read), so only the name tells them apart.</summary>
    public bool IsRaw { get; }

    private Krea2Pipeline(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device, IReadOnlyList<LoraFile> loras)
    {
        (_transformerPath, _encoderPath, _vaePath, _device, _loras) = (transformerPath, encoderPath, vaePath, device, loras);
        IsRaw = IsRawFile(transformerPath);
    }

    /// <summary>Krea-2 by its file name. FLUX.1 Krea dev (<c>flux1-krea-dev</c>) is a FLUX.1.</summary>
    public static bool IsKrea2File(string path)
    {
        string name = Path.GetFileName(path);
        return name.Contains("krea", StringComparison.OrdinalIgnoreCase) && !name.Contains("flux", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The prompt reader and the picture decoder this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ModelFiles.Reader4B, "qwen_image_vae.safetensors");

    /// <summary>
    /// Whether a file is Raw, by its file name alone: the folder is not read, as a Raw file may sit in a folder called krea-2-turbo.
    /// The words are the runs of letters, so "straw" or "database" do not count, while "krea2raw" does. A word containing "turbo" means Turbo.
    /// </summary>
    public static bool IsRawFile(string path)
    {
        var words = NonLetters().Split(Path.GetFileName(path));
        return !words.Any(word => word.Contains("turbo", StringComparison.OrdinalIgnoreCase))
            && words.Any(word => word.Equals("raw", StringComparison.OrdinalIgnoreCase) || word.Equals("base", StringComparison.OrdinalIgnoreCase));
    }

    /// <param name="loras">Add-ons for the transformer.</param>
    public static Krea2Pipeline Load(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device = null, IReadOnlyList<LoraFile>? loras = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, vaePath })
            if (!File.Exists(path)) throw new FileNotFoundException($"Krea-2: file not found: {path}", path);
        return new Krea2Pipeline(transformerPath, encoderPath, vaePath, device, loras ?? []);
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % PixelsPerToken == 0 && height % PixelsPerToken == 0
            ? null
            : $"Krea-2 needs a width and height divisible by {PixelsPerToken} (got {width}x{height}).";

    /// <summary>
    /// The noise levels, as Krea's own code and diffusers' Krea2Pipeline make them: <paramref name="steps"/> levels evenly spaced from 1 down to
    /// 1/steps, each shifted by e^1.15, then 0. The transformer is given the level itself as its time.
    /// stable-diffusion.cpp spreads its levels down to 1/1000 instead, so its last step removes 0.3% of the noise: its 8 steps are the 7 here and one that does next to nothing.
    /// </summary>
    public static float[] Sigmas(int steps = DefaultSteps) => Schedule(steps, MathF.Exp(1.15f));

    /// <summary>
    /// Raw's noise levels: as <see cref="Sigmas"/>, but shifted by e^mu, where mu is a straight line in the picture's token count, from 0.5 at 256 tokens
    /// to 1.15 at 6400, as Krea's and diffusers' schedulers make it. Neither reference clamps it outside that range, so neither does this.
    /// </summary>
    /// <param name="pictureTokens">(width / 16) * (height / 16).</param>
    public static float[] RawSigmas(int steps, int pictureTokens)
    {
        const double lowTokens = 256, highTokens = 6400, lowMu = 0.5, highMu = 1.15;
        double mu = lowMu + (pictureTokens - lowTokens) * (highMu - lowMu) / (highTokens - lowTokens);
        return Schedule(steps, (float)Math.Exp(mu));
    }

    private static float[] Schedule(int steps, float shift)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        var sigmas = new float[steps + 1];
        for (int i = 0; i < steps; i++)
            sigmas[i] = shift / (shift + (1f / (1f - (float)i / steps) - 1f));
        return sigmas;
    }

    /// <param name="steps">0 or less means the model's default: six for Turbo, 52 for Raw.</param>
    /// <param name="guidance">Raw only: above 1, every step also reads <paramref name="negativePrompt"/> (or an empty one) and moves this many times as far
    /// from it as the prompt does, which doubles the time. Negative means Raw's default, 4.5. Turbo takes none and ignores it.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null,
        int steps = 0, float guidance = -1f, string? negativePrompt = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        int h = height / 8, w = width / 8;
        int count = steps > 0 ? steps : IsRaw ? RawSteps : DefaultSteps;
        float[] sigmas = IsRaw ? RawSigmas(count, (width / PixelsPerToken) * (height / PixelsPerToken)) : Sigmas(count);
        float scale = guidance >= 0f ? guidance : RawGuidance;
        bool guided = IsRaw && scale > 1f;

        // Opt-in wall-clock stages, including loads; no prompt or image data is logged.
        bool profile = Environment.GetEnvironmentVariable("STINGRAY_PROFILE_KREA2") == "1";
        var clock = profile ? System.Diagnostics.Stopwatch.StartNew() : null;
        void Mark(string stage)
        {
            if (clock is null) return;
            Console.Error.WriteLine($"[Krea2 profile] {stage}: {clock.Elapsed.TotalSeconds:F3}s");
            clock.Restart();
        }
        using var ahead = ModelReadAhead.Start((_encoderPath, null), (_transformerPath, null), (_vaePath, null));
        status?.Invoke("Encoding the prompt");
        var states = Krea2TextConditioning.Encode(_encoderPath, guided ? [prompt, negativePrompt ?? ""] : [prompt]);
        Mark("text encode");
        DiffusionParityHooks.DumpToFile("STINGRAY_KREA2_DUMP_COND_PATH", states[0]);

        float[] latent;
        status?.Invoke("Loading the transformer");
        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new Krea2Model(weights, device: _device, loras: _loras,
            imageTokens: checked(h / Krea2Params.PatchSize * (w / Krea2Params.PatchSize)), textStateLength: states[0].Length))
        {
            latent = EulerFlowScheduler.SampleNoise(model.Params.LatentChannels * h * w, seed);
            DiffusionParityHooks.TryLoadNoise("STINGRAY_KREA2_INJECT_NOISE_PATH", latent);

            // The prompt's part of the transformer does not change between steps, so each prompt is projected once.
            var context = model.ProjectText(states[0]);
            var negative = guided ? model.ProjectText(states[1]) : null;
            Mark("transformer setup and text projection");
            status?.Invoke(DiffusionBackendResolver.Denoising(_device, model.RunsOnDevice));
            int step = 0;
            latent = EulerFlowScheduler.FromLevels(sigmas).Denoise(latent, (x, sigma) =>
            {
                var velocity = model.Forward(x, h, w, sigma, context);
                if (negative is not null) DiffusionOps.Guide(velocity, model.Forward(x, h, w, sigma, negative), scale);
                Mark($"denoise {++step}");
                return velocity;
            }, progress);
        }
        Mark("transformer release");
        DiffusionParityHooks.DumpToFile("STINGRAY_KREA2_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var weights = SafetensorsLoader.Open(_vaePath))
        using (var vae = new Wan.WanVaeDecoder3D(weights, _device))
            pixels = vae.Decode(latent, 1, h, w)[0];
        Mark("decode");
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
        Mark("save");
    }

    /// <summary>The request's guidance of 1 means nobody set it, so the model's own default applies.</summary>
    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress,
            request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps,
            request.Guidance == 1f ? -1f : request.Guidance, request.NegativePrompt);

    public void Dispose() { }
}
