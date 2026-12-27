namespace OpenTail.Stingray.Diffusion.QwenImage21;

/// <summary>
/// Qwen-Image 2.1, from words or by changing given pictures as the words ask, on the processor or with the transformer's blocks on a graphics device, in plain Euler steps: Turbo in its eight fixed ones,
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
    private readonly string? _eyePath;
    private readonly IComputeBackend? _device;
    private readonly IReadOnlyList<LoraFile>? _loras;

    public bool IsTurbo { get; }

    private static IWeightLoader OpenTransformer(string path) => path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
        ? SafetensorsLoader.Open(path) : GgufWeightLoader.Open(path);

    /// <summary>A Qwen-Image 2.1 transformer is told by its tensor names: the older Qwen-Image files carry similar file names.</summary>
    public static bool IsQwenImage21File(string path)
    {
        if ((!path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) && !path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)) || !File.Exists(path)) return false;
        try
        {
            using var weights = OpenTransformer(path);
            return weights.Contains("txt_in.text_norm.weight") && weights.Contains("modulation.1.weight")
                && (weights.Contains("transformer_blocks.0.img_mlp.gate_up.weight")
                    || (weights.Contains("transformer_blocks.0.img_mlp.gate_layer.weight")
                        && weights.Contains("transformer_blocks.0.img_mlp.proj.weight")));
        }
        catch { return false; }
    }

    /// <summary>The prompt reader and the picture decoder this model needs, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath) => ModelFiles.ReaderAndDecoder(modelPath, ModelFiles.Reader8B, "qwen_image_2.1_vae_bf16.safetensors");

    /// <summary>Whether to use the fixed Turbo schedule, identified by the transformer or its named eight-step Turbo adapter.</summary>
    public static bool UsesTurboSchedule(string path, IReadOnlyList<LoraFile>? loras = null) =>
        Path.GetFileName(path).Contains("turbo", StringComparison.OrdinalIgnoreCase)
        || loras is not null && loras.Any(lora =>
            Path.GetFileName(lora.Path).Contains("turbo", StringComparison.OrdinalIgnoreCase)
            && (Path.GetFileName(lora.Path).Contains("8step", StringComparison.OrdinalIgnoreCase)
                || Path.GetFileName(lora.Path).Contains("8-step", StringComparison.OrdinalIgnoreCase)));

    private QwenImage21Pipeline(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device, string? eyePath,
        IReadOnlyList<LoraFile>? loras)
    {
        (_transformerPath, _encoderPath, _vaePath, _device, _eyePath) = (transformerPath, encoderPath, vaePath, device, eyePath);
        _loras = loras;
        IsTurbo = UsesTurboSchedule(transformerPath, loras);
    }

    /// <param name="eyePath">The prompt encoder's mmproj file, only read to change given pictures.</param>
    public static QwenImage21Pipeline Load(string transformerPath, string encoderPath, string vaePath, IComputeBackend? device = null,
        string? eyePath = null, IReadOnlyList<LoraFile>? loras = null)
    {
        foreach (var path in new[] { transformerPath, encoderPath, vaePath, eyePath })
            if (path is not null && !File.Exists(path)) throw new FileNotFoundException($"Qwen-Image 2.1: file not found: {path}", path);
        return new QwenImage21Pipeline(transformerPath, encoderPath, vaePath, device, eyePath, loras);
    }

    /// <summary>
    /// The seed of an edit's noise. A picture drawn by this model and changed with the same seed (the usual one, as a rule) would otherwise
    /// start from the very noise it was drawn from, which draws it again; so the given pictures count too. Below 0 means a random seed and stays so;
    /// any other gives one that is not below 0, or the edit would not come out the same twice.
    /// </summary>
    internal static int NoiseSeed(int seed, IReadOnlyList<float[]> pictures)
    {
        if (pictures.Count == 0 || seed < 0) return seed;
        uint hash = 2166136261; // FNV-1a over the pictures' bytes
        foreach (var picture in pictures)
            foreach (float value in picture) hash = (hash ^ (byte)(Math.Clamp(value, 0f, 1f) * 255f + 0.5f)) * 16777619;
        return (seed ^ (int)hash) & int.MaxValue;
    }

    /// <summary>Why a picture size is refused, or null. The reference needs multiples of 32.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % 32 == 0 && height % 32 == 0
            ? null
            : $"Qwen-Image 2.1 needs a width and height divisible by 32 (got {width}x{height}).";

    /// <param name="steps">For the full model; 0 or less means <see cref="DefaultSteps"/>. Turbo keeps its own.</param>
    /// <param name="guidance">For the full model: above 1, every step also reads <paramref name="negativePrompt"/> (or an empty one) and moves this many times
    /// as far from it as the prompt does, which doubles the time.</param>
    /// <param name="pictures">Pictures to change or use as the prompt says: red, green, blue in 0..1 [3, height, width], as large as the result.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null,
        int steps = 0, float guidance = 1f, string? negativePrompt = null, IReadOnlyList<float[]>? pictures = null)
    {
        pictures ??= [];
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        if (pictures.Any(p => p.Length != 3 * width * height)) throw new ArgumentException($"A given picture must be {width}x{height}, like the result.", nameof(pictures));
        if (pictures.Count > 0 && _eyePath is null) throw new InvalidOperationException("Qwen-Image 2.1 needs the prompt encoder's mmproj file to change a picture.");
        int h = height / PixelsPerLatent, w = width / PixelsPerLatent;
        float[] sigmas = IsTurbo ? TurboSigmas.ToArray() : Sigmas(steps > 0 ? steps : DefaultSteps, h * w);
        bool guided = !IsTurbo && guidance > 1f;

        using var ahead = ModelReadAhead.Start((_encoderPath, null), (_transformerPath, null), (_vaePath, null));
        QwenImage21Sight[] sights = [];
        float[][] given = [];
        if (pictures.Count > 0)
        {
            status?.Invoke("Looking at the picture");
            sights = QwenImage21TextConditioning.Look(_eyePath!, pictures, width, height);
            status?.Invoke("Preparing the picture");
            using var file = SafetensorsLoader.Open(_vaePath);
            var encoder = new QwenImage21VaeEncoder(file);
            given = [.. pictures.Select(picture => encoder.Encode(picture, height, width))];
        }
        status?.Invoke("Encoding the prompt");
        var states = QwenImage21TextConditioning.Encode(_encoderPath, sights, guided ? [prompt, negativePrompt ?? ""] : [prompt]);
        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_COND_PATH", states[0].Embeds);

        var latent = EulerFlowScheduler.SampleNoise(new QwenImage21Params().LatentChannels * h * w, NoiseSeed(seed, pictures));
        DiffusionParityHooks.TryLoadNoise("STINGRAY_QWENIMAGE21_INJECT_NOISE_PATH", latent);

        using (var weights = OpenTransformer(_transformerPath))
        using (var model = new QwenImage21Model(weights, device: _device, loras: _loras))
        {
            if (given.Length > 0) status?.Invoke("Reading the prompt and the picture");
            QwenImage21Prompt Read((float[] Embeds, int[] PictureStarts) state) =>
                model.ReadPrompt(state.Embeds, [.. given.Select((latent, i) => new QwenImage21Picture(state.PictureStarts[i], latent, h, w))]);
            var read = Read(states[0]);
            var negative = guided ? Read(states[1]) : null;
            status?.Invoke(DiffusionBackendResolver.Denoising(_device, model.RunsOnDevice));
            latent = EulerFlowScheduler.FromLevels(sigmas).Denoise(latent, (x, sigma) =>
            {
                var velocity = model.Forward(x, h, w, sigma, read);
                if (negative is not null) DiffusionOps.Guide(velocity, model.Forward(x, h, w, sigma, negative), guidance);
                return velocity;
            }, progress);
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_QWENIMAGE21_DUMP_LATENT_PATH", latent);

        status?.Invoke("Decoding");
        float[] pixels;
        using (var vae = SafetensorsLoader.Open(_vaePath))
            pixels = OverWhite(new QwenImage21VaeDecoder(vae, device: _device).Decode(latent, h, w));
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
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
