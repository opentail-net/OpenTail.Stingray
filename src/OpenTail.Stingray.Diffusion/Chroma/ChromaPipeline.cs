using System.Text.RegularExpressions;

namespace OpenTail.Stingray.Diffusion.Chroma;

/// <summary>Which of the Chroma1 models a file is.</summary>
public enum ChromaKind { Hd, Flash, Base, Radiance }

/// <summary>How a <see cref="ChromaKind"/> is drawn unless asked otherwise.</summary>
/// <param name="Guidance">1 or less: no guidance, so one pass for each step.</param>
/// <param name="Negative">What guidance leads away from.</param>
/// <param name="Levels">The noise levels for a number of steps.</param>
public sealed record ChromaDefaults(int Steps, float Guidance, string Negative, FlowSteps Method, Func<int, EulerFlowScheduler> Levels);

/// <summary>
/// Chroma1, text to picture: HD, Flash, Base, and Radiance, which draws pixels without a picture decoder. T5 reads the prompt. On the processor, or with the transformer's blocks on a graphics
/// device. The models are loaded one after another, so the text encoder is gone before the transformer is read.
/// </summary>
public sealed partial class ChromaPipeline : IDiffusionPipeline
{
    /// <summary>The most words T5 is given, with the one that ends the prompt.</summary>
    private const int MostWords = 512;

    private const int EndOfText = 1, Padding = 0;

    [GeneratedRegex("[^A-Za-z]+")]
    private static partial Regex NonLetters();

    private readonly string _transformerPath, _t5Path, _t5TokenizerPath;
    private readonly string? _vaePath;
    private readonly IComputeBackend? _device;

    public ChromaKind Kind { get; }

    private ChromaPipeline(string transformerPath, string t5Path, string t5TokenizerPath, string? vaePath, IComputeBackend? device) =>
        (_transformerPath, _t5Path, _t5TokenizerPath, _vaePath, _device, Kind) = (transformerPath, t5Path, t5TokenizerPath, vaePath, device, KindOf(transformerPath));

    /// <summary>Whether a file holds a Chroma1 transformer: by its name, else by its tensors, as the makers call their Radiance files "latest_x0...".</summary>
    public static bool IsChromaFile(string path) => Path.GetFileName(path).Contains("chroma", StringComparison.OrdinalIgnoreCase) || Holds(path, ChromaModel.IsChroma);

    /// <summary>HD, Flash and Base have the same tensors, so only the name tells them apart; Radiance is told by its tensors, or by its name when the file is not there.</summary>
    public static ChromaKind KindOf(string path)
    {
        string[] words = NonLetters().Split(Path.GetFileName(path));
        bool Named(string word) => words.Contains(word, StringComparer.OrdinalIgnoreCase);
        return Named("radiance") || Holds(path, ChromaModel.IsRadiance) ? ChromaKind.Radiance : Named("flash") ? ChromaKind.Flash : Named("base") ? ChromaKind.Base : ChromaKind.Hd;
    }

    public static string NameOf(ChromaKind kind) => $"Chroma1 {(kind == ChromaKind.Hd ? "HD" : kind)}";

    private static bool Holds(string path, Func<IWeightLoader, bool> test)
    {
        if (!File.Exists(path) || !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) && !path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)) return false;
        try
        {
            using var weights = Open(path);
            return test(weights);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or FormatException or System.Text.Json.JsonException) { return false; }
    }

    private static IWeightLoader Open(string path) => path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? GgufWeightLoader.Open(path) : SafetensorsLoader.Open(path);

    /// <summary>ComfyUI's text for Chroma.</summary>
    private const string ComfyNegative = "This low quality greyscale unfinished sketch is inaccurate and flawed. The image is very blurred and lacks detail with excessive chromatic aberrations and artifacts. The image is overly saturated with excessive bloom.";

    /// <summary>
    /// HD: ComfyUI's own workflow, whose unshifted levels "represent the shift intended by the creator". Base: as HD; its makers' scheduler file asks for the beta schedule too.
    /// Flash: its makers' note, "heun 8 steps CFG=1", and the even levels of their scheduler file. Radiance: its makers' own program, but for their 50 steps ("28 is a fast setting").
    /// </summary>
    public static ChromaDefaults DefaultsOf(ChromaKind kind) => kind switch
    {
        ChromaKind.Flash => new(8, 1f, "", FlowSteps.Heun, steps => EulerFlowScheduler.Linear(steps)),
        ChromaKind.Radiance => new(28, 3.5f, "", FlowSteps.Euler, RadianceLevels),
        _ => new(26, 3.5f, ComfyNegative, FlowSteps.Euler, steps => EulerFlowScheduler.Beta(steps)),
    };

    /// <summary>
    /// The schedule of Radiance's makers (<c>euler_cfg</c> with <c>schedule_mu</c> 1): levels closer together in the middle, as a parabola's quantiles over 1024 points are, and then moved
    /// towards the noise.
    /// </summary>
    internal static EulerFlowScheduler RadianceLevels(int steps)
    {
        const int points = 1024;
        var shares = new double[points];
        for (int i = 0; i < points; i++) shares[i] = (i > 0 ? shares[i - 1] : 0) + 2 - 7.7 * Math.Pow(i / (points - 1.0) - 0.5, 2);
        double Level(int point)
        {
            double t = point / (points - 1.0);
            return t / (t + (1 - t) * Math.Exp(-1));
        }
        var levels = new float[steps + 1];   // the last stays 0
        levels[0] = 1f;
        for (int i = 1; i < steps; i++)
        {
            double share = (1 - (double)i / steps) * shares[^1];
            int above = Math.Clamp(Array.FindIndex(shares, s => s >= share), 1, points - 1);
            double part = (share - shares[above - 1]) / (shares[above] - shares[above - 1]);
            levels[i] = (float)(Level(above - 1) + part * (Level(above) - Level(above - 1)));
        }
        return EulerFlowScheduler.FromLevels(levels);
    }

    /// <summary>The files this model needs besides its own, found beside it. A null path is missing.</summary>
    public static (string Needed, string? Path)[] Parts(string modelPath)
    {
        (string, string?)[] reader = [("t5xxl_fp8_e4m3fn.safetensors", ModelFiles.Beside(modelPath, "t5xxl_fp8_e4m3fn.safetensors", "t5xxl*.safetensors")),
            ("tokenizer_2/tokenizer.json (T5)", ModelFiles.Beside(modelPath, Path.Combine("tokenizer_2", "tokenizer.json")))];
        return KindOf(modelPath) == ChromaKind.Radiance ? reader : [.. reader, ("ae.safetensors (FLUX.1's VAE)", ModelFiles.Beside(modelPath, "ae.safetensors"))];
    }

    /// <param name="vaePath">FLUX.1's. Radiance needs none.</param>
    public static ChromaPipeline Load(string transformerPath, string t5Path, string t5TokenizerPath, string? vaePath, IComputeBackend? device = null)
    {
        foreach (var path in new[] { transformerPath, t5Path, t5TokenizerPath, vaePath })
            if (path is not null && !File.Exists(path)) throw new FileNotFoundException($"Chroma: file not found: {path}", path);
        var pipeline = new ChromaPipeline(transformerPath, t5Path, t5TokenizerPath, vaePath, device);
        return vaePath is null && pipeline.Kind != ChromaKind.Radiance ? throw new ArgumentNullException(nameof(vaePath), "This Chroma needs FLUX.1's VAE, ae.safetensors.") : pipeline;
    }

    /// <summary>Why a picture size is refused, or null.</summary>
    public static string? SizeError(int width, int height) =>
        width > 0 && height > 0 && width % 16 == 0 && height % 16 == 0 ? null : $"Chroma needs a width and height divisible by 16 (got {width}x{height}).";

    /// <summary>
    /// The words of a prompt with their end mark, and one of padding after them. Chroma was trained to see that one and no more of them (diffusers' ChromaPipeline and ComfyUI alike), while T5
    /// itself does not look at it.
    /// </summary>
    /// <param name="words">How many are not padding.</param>
    internal static int[] WithPadding(int[] tokens, out int words, out int dropped)
    {
        int[] kept = ImagePipeline.FitT5Tokens(tokens, Math.Min(tokens.Length, MostWords), out dropped);
        words = kept.Length;
        return words < MostWords ? [.. kept, Padding] : kept;
    }

    /// <param name="steps">0 or less means the model's default, as does a negative <paramref name="guidance"/>.</param>
    /// <param name="guidance">Above 1, every step also reads <paramref name="negativePrompt"/> and moves this many times as far from it as the prompt does, which doubles the time.</param>
    /// <param name="negativePrompt">Null for the model's default.</param>
    public void Generate(string prompt, int width, int height, int seed, string outputPath,
        Action<int, int>? progress = null, RRDBNet? upscaler = null, float upscaleBlend = 1f, Action<string>? status = null,
        int steps = 0, float guidance = -1f, string? negativePrompt = null)
    {
        if (SizeError(width, height) is { } error) throw new ArgumentException(error);
        var defaults = DefaultsOf(Kind);
        float scale = guidance >= 0f ? guidance : defaults.Guidance;
        bool guided = scale > 1f;

        using var ahead = ModelReadAhead.Start((_t5Path, null), (_transformerPath, null));
        status?.Invoke("Encoding the prompt");
        float[][] texts = Encode(guided ? [prompt, negativePrompt ?? defaults.Negative] : [prompt]);
        DiffusionParityHooks.DumpToFile("STINGRAY_CHROMA_DUMP_COND_PATH", texts[0]);

        status?.Invoke("Loading the transformer");
        float[] latent;
        int h, w;
        using (var model = new ChromaModel(Open(_transformerPath), _device))
        {
            (h, w) = (height / model.Params.VaeScaleFactor, width / model.Params.VaeScaleFactor);
            latent = EulerFlowScheduler.SampleNoise(model.Params.LatentChannels * h * w, seed);
            DiffusionParityHooks.TryLoadNoise("STINGRAY_CHROMA_INJECT_NOISE_PATH", latent);
            model.Prepare(h, w, texts);
            status?.Invoke(DiffusionBackendResolver.Denoising(_device, model.RunsOnDevice));
            latent = defaults.Levels(steps > 0 ? steps : defaults.Steps).Denoise(latent, (x, level) =>
            {
                var velocity = model.Forward(x, level);
                if (guided) DiffusionOps.Guide(velocity, model.Forward(x, level, prompt: 1), scale);
                return velocity;
            }, progress, steps: defaults.Method);
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_CHROMA_DUMP_LATENT_PATH", latent);

        float[] pixels;
        if (_vaePath is null || Kind == ChromaKind.Radiance)
        {
            pixels = latent;   // the picture itself, from -1 to 1
            for (int i = 0; i < pixels.Length; i++) pixels[i] = Math.Clamp((pixels[i] + 1f) / 2f, 0f, 1f);
        }
        else
        {
            status?.Invoke("Decoding");
            using var vae = new VaeDecoder(SafetensorsLoader.Open(_vaePath), _device);
            pixels = vae.Decode(latent, h, w);
        }
        PictureOutput.Save(outputPath, pixels, width, height, upscaler, upscaleBlend);
    }

    private float[][] Encode(string[] prompts)
    {
        var tokenizer = T5Tokenizer.FromFile(_t5TokenizerPath, maxLen: int.MaxValue);
        using var t5 = new T5Encoder(_t5Path);
        return Array.ConvertAll(prompts, prompt =>
        {
            int[] tokens = WithPadding(prompt.Length == 0 ? [EndOfText] : tokenizer.Tokenize(prompt), out int words, out int dropped);
            if (dropped > 0) Console.Error.WriteLine($"[Chroma] warning: the prompt is longer than the {MostWords} T5 tokens this model takes; the last {dropped} tokens were dropped.");
            return t5.EncodeOn(_device, tokens, words);
        });
    }

    /// <summary>The request's guidance of 1 means nobody set it, so the model's own default applies.</summary>
    public void Generate(ImageGenerationRequest request) =>
        Generate(request.Prompt, request.Width, request.Height, request.Seed, request.OutputPath, request.Progress,
            request.Upscaler, request.UpscaleBlend, request.StatusCallback, request.Steps,
            request.Guidance == 1f ? -1f : request.Guidance, request.NegativePrompt);

    public void Dispose() { }
}
