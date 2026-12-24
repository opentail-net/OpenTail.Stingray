namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// Qwen-Image 2.1, text to picture, on the processor or with the transformer's blocks on a graphics device, in plain Euler steps: Turbo in its eight fixed ones,
/// the full model in any number (the authors use 40). The authors use no guidance with either; the full model takes it on request.
/// The three models are loaded one after another, so the text encoder is gone before the transformer is read.
/// </summary>
public sealed class QwenImage21Pipeline : IDiffusionPipeline
{
    /// <summary>Turbo's noise levels: its model_index.json's sample_sigmas followed by 0.</summary>
    public static ReadOnlySpan<float> TurboSigmas => [1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0f];

    public const int TurboSteps = 8, DefaultSteps = 40;
    private const int PixelsPerLatent = 16;

    /// <summary>
    /// The full model's noise levels, as diffusers' FlowMatchEulerDiscreteScheduler makes them from the model's scheduler_config.json: evenly spaced
    /// from 1 to 1/steps, shifted towards 1 the more the larger the picture is, stretched to end at 0.02, and followed by 0.
    /// </summary>
    /// <param name="pictureTokens">Latent height times latent width.</param>
    public static float[] Sigmas(int steps, int pictureTokens)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 2);
        const double last = 0.02, baseShift = 0.5, maxShift = 0.9, baseTokens = 256, maxTokens = 8192;
        double shift = Math.Exp(baseShift + (pictureTokens - baseTokens) * (maxShift - baseShift) / (maxTokens - baseTokens));
        double Shifted(int step) => shift / (shift + 1 / (1 - (double)step / steps) - 1);
        double stretch = (1 - last) / (1 - Shifted(steps - 1));
        return [.. Enumerable.Range(0, steps).Select(step => (float)(1 - (1 - Shifted(step)) * stretch)), 0f];
    }

    private readonly string _transformerPath, _encoderPath, _vaePath;
    private readonly IComputeBackend? _device;

    /// <summary>Whether the file is Turbo, which only its name tells: the tensors are named and shaped alike.</summary>
    public bool IsTurbo { get; }

    private QwenImage21Pipeline(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device)
    {
        (_transformerPath, _encoderPath, _vaePath, _device) = (transformerPath, encoderPath, vaePath, device);
        IsTurbo = Path.GetFileName(transformerPath).Contains("turbo", StringComparison.OrdinalIgnoreCase);
    }

    public static QwenImage21Pipeline Load(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, vaePath })
            if (!File.Exists(path)) throw new FileNotFoundException($"Qwen-Image 2.1: file not found: {path}", path);
        return new QwenImage21Pipeline(transformerPath, encoderPath, vaePath, device);
    }

    /// <summary>Why a picture size is refused, or null. The reference needs multiples of 32.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % 32 == 0 && height % 32 == 0
            ? null
            : $"Qwen-Image 2.1 needs a width and height divisible by 32 (got {width}x{height}).";

    /// <param name="steps">For the full model; 0 or less means <see cref="DefaultSteps"/>. Turbo keeps its own.</param>
    /// <param name="guidance">For the full model: above 1, every step also reads <paramref name="negativePrompt"/> (or an empty one) and moves this many times
    /// as far from it as the prompt does, which doubles the time.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null,
        int steps = 0, float guidance = 1f, string? negativePrompt = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        int h = height / PixelsPerLatent, w = width / PixelsPerLatent;
        float[] sigmas = IsTurbo ? TurboSigmas.ToArray() : Sigmas(steps > 0 ? steps : DefaultSteps, h * w);
        bool guided = !IsTurbo && guidance > 1f;

        using var ahead = ModelReadAhead.Start((_encoderPath, null), (_transformerPath, null), (_vaePath, null));
        status?.Invoke("Encoding the prompt");
        var states = QwenImage21TextConditioning.Encode(_encoderPath, guided ? [prompt, negativePrompt ?? ""] : [prompt]);
        float[] embeds = states[0];
        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_COND_PATH", embeds);

        var latent = EulerFlowScheduler.SampleNoise(new QwenImage21Params().LatentChannels * h * w, seed);
        DiffusionParityHooks.TryLoadNoise("STINGRAY_QWENIMAGE21_INJECT_NOISE_PATH", latent);

        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new QwenImage21Model(weights, device: _device))
        {
            status?.Invoke(model.RunsOnDevice ? $"Denoising on {_device!.Name}"
                : _device is null ? "Denoising" : $"Denoising on the processor, as the transformer does not fit on {_device.Name}");
            var read = model.ReadPrompt(embeds);
            var negative = guided ? model.ReadPrompt(states[1]) : null;
            for (int step = 0; step < sigmas.Length - 1; step++)
            {
                var velocity = model.Forward(latent, h, w, sigmas[step], read);
                if (negative is not null)
                {
                    var away = model.Forward(latent, h, w, sigmas[step], negative);
                    for (int i = 0; i < velocity.Length; i++) velocity[i] = away[i] + guidance * (velocity[i] - away[i]);
                }
                float delta = sigmas[step + 1] - sigmas[step];
                for (int i = 0; i < latent.Length; i++) latent[i] += delta * velocity[i];
                progress?.Invoke(step + 1, sigmas.Length - 1);
            }
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var vae = SafetensorsLoader.Open(_vaePath))
            pixels = OverWhite(new QwenImage21VaeDecoder(vae, device: _device).Decode(latent, h, w));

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

    /// <summary>
    /// RGB from the decoder's RGBA, over white: both references keep the fourth channel as straight transparency, and our picture
    /// writer takes RGB. An ordinary picture is opaque, where this changes nothing.
    /// </summary>
    internal static float[] OverWhite(float[] rgba)
    {
        int area = rgba.Length / 4;
        var rgb = new float[3 * area];
        for (int i = 0; i < rgb.Length; i++)
        {
            float alpha = rgba[3 * area + i % area];
            rgb[i] = rgba[i] * alpha + 1f - alpha;
        }
        return rgb;
    }

    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress,
            request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps, request.Guidance, request.NegativePrompt);

    public void Dispose() { }
}
