namespace OpenTail.Stingray.Diffusion.Krea2;

/// <summary>
/// Krea-2 Turbo, text to picture, on the processor or with the transformer's blocks on a graphics device: Euler steps without guidance (six unless asked otherwise), and the Qwen-Image (Wan 2.1) decoder.
/// The three models are loaded one after another, so the text encoder is gone before the transformer is read.
/// </summary>
public sealed class Krea2Pipeline : IDiffusionPipeline
{
    /// <summary>
    /// Krea uses 8. Six showed no loss over seven pictures (hands, faces, writing; 512x512, 2026-12-23) and take a quarter less time; four lose fine texture.
    /// </summary>
    public const int DefaultSteps = 6;

    /// <summary>Image pixels per latent cell (8) times the patch (2).</summary>
    private const int PixelsPerToken = 16;

    private readonly string _transformerPath, _encoderPath, _vaePath;
    private readonly IComputeBackend? _device;

    private Krea2Pipeline(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device) =>
        (_transformerPath, _encoderPath, _vaePath, _device) = (transformerPath, encoderPath, vaePath, device);

    public static Krea2Pipeline Load(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, vaePath })
            if (!File.Exists(path)) throw new FileNotFoundException($"Krea-2: file not found: {path}", path);
        return new Krea2Pipeline(transformerPath, encoderPath, vaePath, device);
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
    public static float[] Sigmas(int steps = DefaultSteps)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        var sigmas = new float[steps + 1];
        float shift = MathF.Exp(1.15f);
        for (int i = 0; i < steps; i++)
            sigmas[i] = shift / (shift + (1f / (1f - (float)i / steps) - 1f));
        return sigmas;
    }

    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null, int steps = DefaultSteps)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        int h = height / 8, w = width / 8;

        status?.Invoke("Encoding the prompt");
        var states = Krea2TextConditioning.Encode(_encoderPath, prompt);
        DiffusionParityHooks.DumpToFile("STINGRAY_KREA2_DUMP_COND_PATH", states);

        float[] latent;
        status?.Invoke("Loading the transformer");
        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new Krea2Model(weights, device: _device))
        {
            latent = EulerFlowScheduler.SampleNoise(model.Params.LatentChannels * h * w, seed);
            DiffusionParityHooks.TryLoadNoise("STINGRAY_KREA2_INJECT_NOISE_PATH", latent);

            var context = model.ProjectText(states);
            var sigmas = Sigmas(steps);
            status?.Invoke(model.RunsOnDevice ? $"Denoising on {_device!.Name}"
                : _device is null ? "Denoising" : $"Denoising on the processor, as the transformer does not fit on {_device.Name}");
            for (int step = 0; step < steps; step++)
            {
                var velocity = model.Forward(latent, h, w, sigmas[step], context);
                float delta = sigmas[step + 1] - sigmas[step];
                for (int i = 0; i < latent.Length; i++) latent[i] += delta * velocity[i];
                progress?.Invoke(step + 1, steps);
            }
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_KREA2_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var weights = SafetensorsLoader.Open(_vaePath))
        using (var vae = new Wan.WanVaeDecoder3D(weights))
            pixels = vae.Decode(latent, 1, h, w)[0];

        if (upscaler is not null)
        {
            var before = pixels;
            int fromWidth = width, fromHeight = height;
            (pixels, width, height) = upscaler.Upscale(pixels, width, height);
            if (upscaleBlend < 1f)
                pixels = DiffusionOps.BlendRgb(pixels, DiffusionOps.UpsampleBicubic(before, 3, fromHeight, fromWidth, height, width), upscaleBlend);
        }
        PngWriter.Write(outputPath, pixels, width, height);
    }

    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress,
            request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps > 0 ? request.Steps : DefaultSteps);

    public void Dispose() { }
}
