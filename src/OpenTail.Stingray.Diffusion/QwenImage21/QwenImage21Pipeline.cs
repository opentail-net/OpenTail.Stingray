namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// Qwen-Image 2.1 Turbo, text to picture, on the processor or with the transformer's blocks on a graphics device: eight plain Euler steps on the authors' noise levels without guidance.
/// The three models are loaded one after another, so the text encoder is gone before the transformer is read.
/// </summary>
public sealed class QwenImage21Pipeline : IDiffusionPipeline
{
    /// <summary>model_index.json's sample_sigmas followed by 0.</summary>
    public static ReadOnlySpan<float> Sigmas => [1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0f];

    public const int Steps = 8;
    private const int PixelsPerLatent = 16;

    private readonly string _transformerPath, _encoderPath, _vaePath;
    private readonly IComputeBackend? _device;

    private QwenImage21Pipeline(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device) =>
        (_transformerPath, _encoderPath, _vaePath, _device) = (transformerPath, encoderPath, vaePath, device);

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

    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        int h = height / PixelsPerLatent, w = width / PixelsPerLatent;

        status?.Invoke("Encoding the prompt");
        var (embeds, _) = QwenImage21TextConditioning.Encode(_encoderPath, prompt);
        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_COND_PATH", embeds);

        var latent = EulerFlowScheduler.SampleNoise(new QwenImage21Params().LatentChannels * h * w, seed);
        DiffusionParityHooks.TryLoadNoise("STINGRAY_QWENIMAGE21_INJECT_NOISE_PATH", latent);

        using (var weights = GgufWeightLoader.Open(_transformerPath))
        using (var model = new QwenImage21Model(weights, device: _device))
        {
            status?.Invoke(model.RunsOnDevice ? $"Denoising on {_device!.Name}"
                : _device is null ? "Denoising" : $"Denoising on the processor, as the transformer does not fit on {_device.Name}");
            var read = model.ReadPrompt(embeds);
            for (int step = 0; step < Steps; step++)
            {
                var velocity = model.Forward(latent, h, w, Sigmas[step], read);
                float delta = Sigmas[step + 1] - Sigmas[step];
                for (int i = 0; i < latent.Length; i++) latent[i] += delta * velocity[i];
                progress?.Invoke(step + 1, Steps);
            }
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var vae = SafetensorsLoader.Open(_vaePath))
            pixels = OverWhite(new QwenImage21VaeDecoder(vae).Decode(latent, h, w));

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
            request.Upscaler, request.UpscaleBlend, request.StatusCallback);

    public void Dispose() { }
}
