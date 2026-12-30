using System.Diagnostics;
using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>The versions of Wan 2.2 5B that draw in a few steps.</summary>
public enum WanFewSteps
{
    /// <summary>Any other Wan.</summary>
    None,
    /// <summary>FastWan 2.2: three steps at fixed noise levels.</summary>
    FastWan,
    /// <summary>Wan2.2-TI2V-5B-Turbo: four steps, made for clips that start from a picture.</summary>
    Turbo,
}

/// <summary>
/// Clips and pictures with Wan 2.1 and 2.2: from words, and with Wan 2.2 5B also from a picture that the clip starts with. The A14B pair of Wan 2.2 shares the steps between two
/// transformers. Reference: stable-diffusion.cpp, checkout 3c7d6a5.
/// </summary>
public sealed class WanPipeline : IDiffusionPipeline
{
    /// <summary>Rows of text the transformer reads, the empty ones as zeros. They count: with 226, as here until 2026-12-26, one step of the 5B is 2.9% off instead of 0.15%.</summary>
    public const int TextRows = 512;

    /// <summary>The noise levels that FastWan was trained for, its makers' times 1000, 757 and 522.</summary>
    private static readonly float[] s_fastLevels = [1f, 0.757f, 0.522f, 0f];

    /// <summary>What Turbo was trained with. Its makers' own script leaves it out and so draws with 8, which gives clips of the same quality (2026-12-27).</summary>
    private const float TurboShift = 5f;

    private readonly IWeightLoader _weights, _converterWeights;
    private readonly WanModel _transformer;
    private readonly WanModel? _highNoiseTransformer;
    private readonly WanVaeDecoder3D _vae;
    private readonly float _highNoiseBoundary;
    private bool _disposed;

    public string Architecture => "WanVideo";

    /// <summary>The 5B in a version for a few steps, told by the file's name. Both draw without guidance and get fresh noise after each step.</summary>
    public WanFewSteps FewSteps { get; }

    /// <summary>Wan 2.2 5B, which can start from a picture and makes 24 pictures a second; the other models make 16.</summary>
    public bool Is5B => _transformer.Channels == 48;

    public bool HasHighNoiseTransformer => _highNoiseTransformer is not null;

    /// <summary>Width and height must be multiples of this.</summary>
    public int SizeStep => 2 * _vae.SpatialScale;

    public int PicturesPerSecond => Is5B ? 24 : 16;

    /// <summary>What the makers use for this model; for Wan 2.1 this project's own choice of 20 steps.</summary>
    public (int Steps, float Guidance, float Shift) Defaults => DefaultsOf(FewSteps, Is5B);

    internal static (int Steps, float Guidance, float Shift) DefaultsOf(WanFewSteps fewSteps, bool is5B) => fewSteps switch
    {
        WanFewSteps.FastWan => (s_fastLevels.Length - 1, 1f, 5f), // its levels are fixed, so the shift says nothing
        WanFewSteps.Turbo => (4, 1f, TurboShift),
        _ => is5B ? (50, 5f, 5f) : (20, 6f, 3f),
    };

    internal static WanFewSteps FewStepsOf(string fileName, bool is5B) =>
        !is5B ? WanFewSteps.None
        : fileName.Contains("fastwan", StringComparison.OrdinalIgnoreCase) ? WanFewSteps.FastWan
        : fileName.Contains("turbo", StringComparison.OrdinalIgnoreCase) ? WanFewSteps.Turbo
        : WanFewSteps.None;

    /// <summary>Told how long each part took.</summary>
    public Action<string>? Log { get; set; }

    internal WanPipeline(IWeightLoader weights, IWeightLoader converterWeights, WanModel transformer, WanVaeDecoder3D vae, string name,
        WanModel? highNoiseTransformer = null, float highNoiseBoundary = 0.5f)
    {
        (_weights, _converterWeights, _transformer, _vae, _highNoiseTransformer, _highNoiseBoundary) = (weights, converterWeights, transformer, vae, highNoiseTransformer, highNoiseBoundary);
        if (highNoiseTransformer is not null && (highNoiseTransformer.InputChannels != transformer.InputChannels || highNoiseTransformer.Channels != transformer.Channels))
            throw new ArgumentException("The high- and low-noise Wan transformers must use the same input and output channels.", nameof(highNoiseTransformer));
        if (!float.IsFinite(highNoiseBoundary) || highNoiseBoundary <= 0f || highNoiseBoundary >= 1f)
            throw new ArgumentOutOfRangeException(nameof(highNoiseBoundary), "The expert boundary must be strictly between zero and one.");
        FewSteps = FewStepsOf(name, Is5B);
        if (_transformer.Channels != _vae.LatentChannels)
            throw new InvalidOperationException($"This Wan model has {_transformer.Channels} channels, its converter {_vae.LatentChannels}. Wan 2.2 5B needs wan2.2_vae.safetensors, the other models Wan2.1_VAE.safetensors.");
    }

    public static WanPipeline Load(string modelPath, string? vaePath = null, IComputeBackend? backend = null,
        string? highNoiseModelPath = null, IReadOnlyList<LoraFile>? lowNoiseLoras = null, IReadOnlyList<LoraFile>? highNoiseLoras = null,
        float highNoiseBoundary = 0.5f)
    {
        static IWeightLoader Open(string path) => path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? GgufWeightLoader.Open(path) : SafetensorsLoader.Open(path);

        if ((lowNoiseLoras is { Count: > 0 } || highNoiseLoras is { Count: > 0 })
            && (highNoiseModelPath is null || lowNoiseLoras is not { Count: > 0 } || highNoiseLoras is not { Count: > 0 }))
            throw new ArgumentException("Wan expert LoRAs must be provided for both experts together with the high-noise checkpoint.");
        if (lowNoiseLoras?.Count != highNoiseLoras?.Count)
            throw new ArgumentException("Provide the same number of low- and high-noise Wan LoRAs so each adapter has a matching expert pair.");

        // A supplied converter is part of the requested model. Do not silently use the
        // transformer file in its place when the path is wrong.
        if (!string.IsNullOrWhiteSpace(vaePath) && !File.Exists(vaePath))
            throw new FileNotFoundException("The requested Wan VAE converter was not found.", vaePath);

        var weights = Open(modelPath);
        var converter = !string.IsNullOrWhiteSpace(vaePath) ? Open(vaePath) : weights;
        var transformer = new WanModel(weights, prefix: "", backend: backend, loras: lowNoiseLoras);
        WanModel? highNoiseTransformer = null;
        try
        {
            if (!string.IsNullOrWhiteSpace(highNoiseModelPath))
                highNoiseTransformer = new WanModel(Open(highNoiseModelPath), prefix: "", backend: backend, loras: highNoiseLoras);
            else if (highNoiseLoras is [_, ..])
                throw new ArgumentException("High-noise LoRAs require a high-noise transformer checkpoint.", nameof(highNoiseLoras));
            return new WanPipeline(weights, converter, transformer, new WanVaeDecoder3D(converter, backend), Path.GetFileName(modelPath), highNoiseTransformer, highNoiseBoundary);
        }
        catch
        {
            highNoiseTransformer?.Dispose();
            transformer.Dispose();
            if (converter != weights) converter.Dispose();
            throw;
        }
    }

    /// <summary>The pictures of a clip, each [3, height, width] in 0..1. They are also written to <paramref name="outputPath"/>, if there is one.</summary>
    /// <param name="prompt">Not read: <paramref name="textContext"/> is what counts, and without it the clip follows nothing. The same goes for <paramref name="negativePrompt"/>.</param>
    /// <param name="numFrames">Pictures: 1, or 4 n + 1.</param>
    /// <param name="textContext">The encoder's rows for the prompt [<see cref="TextRows"/>, 4096].</param>
    /// <param name="initImageRgb">The picture the clip starts from, [3, height, width] in 0..1. Wan 2.2 5B or A14B I2V.</param>
    /// <param name="highNoiseTransformer">The A14B pair's model for the levels from <paramref name="highNoiseBoundary"/> up. It runs on the processor only.</param>
    public List<float[]> Generate(
        string prompt,
        string? negativePrompt = null,
        int width = 832,
        int height = 480,
        int numFrames = 1,
        int steps = 20,
        float guidance = 6.0f,
        float flowShift = 3.0f,
        int seed = -1,
        string? outputPath = "output.png",
        Action<int, int>? progress = null,
        RRDBNet? upscaler = null,
        float upscaleBlend = 1.0f,
        float[]? textContext = null,
        float[]? negativeTextContext = null,
        float[]? initImageRgb = null,
        WanModel? highNoiseTransformer = null,
        float highNoiseBoundary = 0.5f)
    {
        if (width % SizeStep != 0 || height % SizeStep != 0)
            throw new ArgumentException($"Width and height must be divisible by {SizeStep} (got {width}x{height})");
        if (numFrames < 1 || (numFrames - 1) % WanVaeDecoder3D.TemporalScale != 0)
            throw new ArgumentException($"A clip has 4 n + 1 pictures, such as 49 or 121 (got {numFrames})");
        if (FewSteps == WanFewSteps.FastWan && steps != s_fastLevels.Length - 1)
            throw new ArgumentException($"FastWan draws in {s_fastLevels.Length - 1} steps (got {steps})");
        if (initImageRgb is not null && !Is5B && !_transformer.RequiresImageConditioning)
            throw new NotSupportedException("This Wan transformer draws from words alone; a picture requires 5B or A14B I2V.");
        if (_transformer.RequiresImageConditioning && initImageRgb is null)
            throw new ArgumentException("Wan A14B I2V requires a start picture.", nameof(initImageRgb));
        WanModel? activeHighNoiseTransformer = highNoiseTransformer ?? _highNoiseTransformer;
        float activeHighNoiseBoundary = highNoiseTransformer is null ? _highNoiseBoundary : highNoiseBoundary;
        if (activeHighNoiseTransformer is not null && (activeHighNoiseTransformer.InputChannels != _transformer.InputChannels || activeHighNoiseTransformer.Channels != _transformer.Channels))
            throw new ArgumentException("The high- and low-noise Wan transformers must use the same input and output channels.", nameof(highNoiseTransformer));

        int h = height / _vae.SpatialScale, w = width / _vae.SpatialScale, frames = (numFrames - 1) / WanVaeDecoder3D.TemporalScale + 1;
        var clock = Stopwatch.StartNew();
        void Took(string part)
        {
            Log?.Invoke($"{part}: {clock.Elapsed.TotalSeconds:F1} s");
            clock.Restart();
        }

        float[]? start = null;
        float[]? conditioning = null;
        if (initImageRgb is not null)
        {
            if (Is5B)
                start = new WanPictureEncoder(_converterWeights).Encode(initImageRgb, height, width);
            else
            {
                using var encoder = new WanA14BImageEncoder(_converterWeights);
                conditioning = WanA14BConditioning.Pack(encoder.Encode(initImageRgb, height, width, numFrames), frames, h, w);
                if (_transformer.Backend is not null) Log?.Invoke("A14B I2V uses the processor transformer path.");
            }
            Took("Start picture");
        }

        float[] levels = LevelsOf(FewSteps, steps, flowShift);
        var latent = Denoise(EulerFlowScheduler.SampleNoise(_transformer.Channels * frames * h * w, seed), levels, start, conditioning, frames, h, w, guidance,
            textContext ?? new float[TextRows * WanModel.TextDim], negativeTextContext ?? new float[TextRows * WanModel.TextDim], seed, progress, activeHighNoiseTransformer, activeHighNoiseBoundary);
        Took($"{steps} steps");

        // The clip's converter needs the room more than the transformer does, which has nothing left to do.
        if (frames > 1) _transformer.ReleaseGpuWeights();
        var pictures = _vae.Decode(latent, frames, h, w);
        Took($"{pictures.Count} pictures from the result");

        if (upscaler is not null)
        {
            for (int i = 0; i < pictures.Count; i++)
            {
                var before = pictures[i];
                var (larger, largerWidth, largerHeight) = upscaler.Upscale(before, width, height);
                pictures[i] = upscaleBlend < 1f ? DiffusionOps.BlendRgb(larger, DiffusionOps.UpsampleBicubic(before, 3, height, width, largerHeight, largerWidth), upscaleBlend) : larger;
                if (i == pictures.Count - 1) (width, height) = (largerWidth, largerHeight);
            }
        }
        if (outputPath is null) return pictures;
        if (pictures.Count == 1) PngWriter.Write(outputPath, pictures[0], width, height);
        else VideoFrameExporter.Export(outputPath, pictures, width, height, PicturesPerSecond);
        return pictures;
    }

    /// <summary>
    /// What the transformer is told for a noise level. The versions for a few steps were trained at whole times, and a time of 521 instead of 522 already moves FastWan's result by 13%.
    /// </summary>
    internal static float TimeOf(WanFewSteps fewSteps, float level) => fewSteps == WanFewSteps.None ? level * 1000f : MathF.Floor(level * 1000f + 0.01f);

    /// <summary>The noise level that each step starts from, and the 0 at the end.</summary>
    internal static float[] LevelsOf(WanFewSteps fewSteps, int steps, float shift) => fewSteps == WanFewSteps.FastWan ? s_fastLevels : [.. EulerFlowScheduler.Linear(steps, shift).Timesteps, 0f];

    /// <summary>Follows the transformer from noise to the clip's compressed frames.</summary>
    /// <param name="start">The compressed start picture: it stays the first frame throughout, and the transformer is told that it has no noise.</param>
    private float[] Denoise(float[] latent, float[] levels, float[]? start, float[]? conditioning, int frames, int h, int w, float guidance, float[] text, float[] negative, int seed,
        Action<int, int>? progress, WanModel? highNoiseTransformer, float highNoiseBoundary)
    {
        int channels = _transformer.Channels, places = h * w, steps = levels.Length - 1, tokens = frames * places / 4;
        void PutStart()
        {
            for (int c = 0; start is not null && c < channels; c++) start.AsSpan(c * places, places).CopyTo(latent.AsSpan(c * frames * places));
        }

        using var device = conditioning is null && highNoiseTransformer is null && _transformer.Backend is IImageOpsBackend ops ? new OnDevice(_transformer, ops, text, guidance > 1f ? negative : null, frames, h, w, start is not null) : null;
        var crossCaches = new WanCrossAttentionCaches(tokens, text, negative);
        float[] OnProcessor(float level)
        {
            var model = highNoiseTransformer is not null && level >= highNoiseBoundary ? highNoiseTransformer : _transformer;
            var velocity = model.Forward(latent, TimeOf(FewSteps, level), text, frames, h, w, crossCaches.For(model, false), start is not null, conditioning);
            if (guidance <= 1f) return velocity;
            var without = model.Forward(latent, TimeOf(FewSteps, level), negative, frames, h, w, crossCaches.For(model, true), start is not null, conditioning);
            for (int i = 0; i < velocity.Length; i++) velocity[i] = without[i] + guidance * (velocity[i] - without[i]);
            return velocity;
        }

        PutStart();
        for (int step = 0; step < steps; step++)
        {
            float level = levels[step], next = levels[step + 1];
            var velocity = device?.Step(latent, TimeOf(FewSteps, level), guidance) ?? OnProcessor(level);
            if (FewSteps != WanFewSteps.None && next > 0f)
            {
                // To the finished clip as this step sees it, and from there back to the next level with new noise.
                var noise = EulerFlowScheduler.SampleNoise(latent.Length, seed < 0 ? -1 : (seed + 1_000_003 * (step + 1)) & int.MaxValue);
                for (int i = 0; i < latent.Length; i++) latent[i] = (1f - next) * (latent[i] - level * velocity[i]) + next * noise[i];
            }
            else TensorPrimitives.MultiplyAdd(velocity, next - level, latent, latent);
            PutStart();
            progress?.Invoke(step + 1, steps);
        }
        return latent;
    }

    /// <summary>The transformer on the graphics device, with room for one clip's size and text.</summary>
    private sealed class OnDevice : IDisposable
    {
        private readonly WanModel _model;
        private readonly IImageOpsBackend _ops;
        private readonly WanGpuWeights _weights;
        private readonly WanGpuWorkspace _text;
        private readonly WanGpuWorkspace? _negative;
        private readonly int _frames, _h, _w;

        public OnDevice(WanModel model, IImageOpsBackend ops, float[] text, float[]? negative, int frames, int h, int w, bool startsFromPicture)
        {
            (_model, _ops, _frames, _h, _w, _weights) = (model, ops, frames, h, w, model.GetOrCreateGpuWeights());
            int perFrame = h * w / 4;
            var (cos, sin) = WanRoPE.Compute3DRoPECompact(frames, h / 2, w / 2, headDim: model.HeadDim);
            WanGpuWorkspace Prepare(float[] context)
            {
                // As long as the text that was given: a longer one than the workspace was made for would run over its end.
                var made = new WanGpuWorkspace(ops, frames * perFrame, model.Dim, model.FfnDim, model.NumLayers, context.Length / WanModel.TextDim, cos, sin, headDim: model.HeadDim,
                    patchValues: model.PatchValues, cleanTokens: startsFromPicture ? perFrame : 0);
                model.PrecomputeCrossKvCacheGpu(context, made, _weights, ops);
                return made;
            }
            _text = Prepare(text);
            _negative = negative is null ? null : Prepare(negative);
        }

        public float[] Step(float[] latent, float time, float guidance) => _model.ForwardGpuStep(latent, time, _frames, _h, _w, _text, _negative, guidance, _weights, _ops);

        public void Dispose()
        {
            _text.Dispose();
            _negative?.Dispose();
        }
    }

    public void Generate(ImageGenerationRequest request)
    {
        var (steps, guidance, shift) = Defaults;
        Generate(
            request.Prompt,
            width: request.Width <= 0 ? 832 : request.Width,
            height: request.Height <= 0 ? 480 : request.Height,
            numFrames: Math.Max(1, request.VideoFrames),
            steps: request.Steps <= 0 ? steps : request.Steps,
            guidance: request.Guidance == 1.0f ? guidance : request.Guidance,
            flowShift: shift,
            seed: request.Seed,
            outputPath: request.OutputPath,
            progress: request.Progress,
            upscaler: request.Upscaler,
            upscaleBlend: request.UpscaleBlend);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _transformer.Dispose();
        if (_highNoiseTransformer is not null && _highNoiseTransformer != _transformer) _highNoiseTransformer.Dispose();
        _vae.Dispose();
        if (_converterWeights != _weights) _converterWeights.Dispose();
        _weights.Dispose();
    }
}
