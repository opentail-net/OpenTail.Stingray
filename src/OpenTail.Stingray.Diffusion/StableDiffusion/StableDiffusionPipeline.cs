using OpenTail.Stingray.Diffusion.ControlNet;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.StableDiffusion;

/// <summary>
/// Native C# Stable Diffusion 1.5 end-to-end inference pipeline.
/// Reference: stable-diffusion.cpp:src/stable-diffusion.cpp:sd_type_t::SD1_x
/// </summary>
public sealed class StableDiffusionPipeline : IDiffusionPipeline
{
    private readonly IWeightLoader _weights;
    private readonly ClipTokenizer _tokenizer;
    private readonly ClipLEncoder _textEncoder;
    private readonly UNet2DConditionModel _unet;
    private readonly VaeDecoder _vae;
    private SafetensorsLoader? _ownConverter; // a converter in a file of its own, which then also reads pictures; _vae disposes it
    private bool _disposed;
    private ModelReadAhead? _ahead;
    private UploadsAhead? _uploads;

    public string Architecture => "StableDiffusion1.5";

    public StableDiffusionPipeline(
        IWeightLoader weights,
        ClipTokenizer tokenizer,
        ClipLEncoder textEncoder,
        UNet2DConditionModel unet,
        VaeDecoder vae)
    {
        _weights = weights;
        _tokenizer = tokenizer;
        _textEncoder = textEncoder;
        _unet = unet;
        _vae = vae;
    }

    /// <summary>
    /// Loads a Stable Diffusion 1.5 pipeline from a unified checkpoint (.safetensors or .gguf).
    /// </summary>
    /// <param name="vaePath">A converter to use instead of the checkpoint's own, as the makers of some versions recommend: a safetensors file in the original
    /// format, such as <c>vae-ft-mse-840000-ema-pruned.safetensors</c>.</param>
    /// <param name="loras">Add-ons to work into the weights (<see cref="LoraWeights"/>).</param>
    public static StableDiffusionPipeline Load(string modelPath, string? tokenizerPath = null, IComputeBackend? backend = null, string? vaePath = null, IReadOnlyList<LoraFile>? loras = null)
    {
        if (vaePath is not null && !File.Exists(vaePath)) throw new FileNotFoundException($"Stable Diffusion: VAE file not found: {vaePath}", vaePath);
        IWeightLoader weights = LoraWeights.OpenCheckpoint(modelPath, loras);

        // Only once the file is known to open. A failure below leaves the thread to end by itself.
        var ahead = ModelReadAhead.Start((modelPath, null));

        tokenizerPath ??= ClipTokenizer.FileFor(modelPath);

        var tokenizer = ClipTokenizer.FromFile(tokenizerPath);

        var clipLoader = new PrefixWeightLoader(weights, "cond_stage_model.transformer.");
        var clip = new ClipLEncoder(clipLoader);

        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        var unet = new UNet2DConditionModel(unetLoader, prefix: "", backend: backend);

        var ownConverter = vaePath is null ? null : SafetensorsLoader.Open(vaePath);
        var vae = new VaeDecoder(ownConverter ?? (IWeightLoader)new PrefixWeightLoader(weights, "first_stage_model."), backend: backend);

        // With a GPU backend, build the resident weights now, as sd.cpp does at model load: while the prompt is read where the
        // device allows it, before it otherwise, so that the first Generate does not pay for the upload.
        var uploads = UploadsAhead.Start(backend, [.. unet.GpuUploads(), vae.EnsureGpuResident]);
        if (backend is not null && uploads is null)
        {
            unet.EnsureGpuResident();
            vae.EnsureGpuResident();
        }

        return new StableDiffusionPipeline(weights, tokenizer, clip, unet, vae) { _ahead = ahead, _uploads = uploads, _ownConverter = ownConverter };
    }

    /// <summary>Stable Diffusion 1.5's guidance when none is given: calmer skin and colours than the customary 7.5 (the owner's choice, 2026-12-24).</summary>
    public const float DefaultGuidance = 5f;

    /// <summary>
    /// Generates an image from a text prompt and saves to disk as PNG. Supports text-to-image, img2img, inpainting, and ControlNet guidance.
    /// </summary>
    /// <param name="mask">The part of <paramref name="initImageRgb"/> to draw anew; the rest stays as it is.</param>
    public void Generate(
        string prompt,
        string? negativePrompt = null,
        int width = 512,
        int height = 512,
        int steps = 20,
        float guidance = DefaultGuidance,
        int seed = -1,
        DiffusionSchedulerType schedulerType = DiffusionSchedulerType.Euler,
        string outputPath = "output.png",
        Action<int, int>? progress = null,
        RRDBNet? upscaler = null,
        float upscaleBlend = 1.0f,
        float[]? initImageRgb = null,
        float strength = 0.75f,
        ControlNetModel? controlNet = null,
        float[]? controlHintRgb = null,
        float controlStrength = 1.0f,
        TimestepSpacing timestepSpacing = TimestepSpacing.Linspace,
        SecondPass? secondPass = null,
        InpaintMask? mask = null)
    {
        if (width % 8 != 0 || height % 8 != 0)
            throw new ArgumentException($"Width and height must be divisible by 8 (got {width}x{height})");
        if (secondPass is not null && controlHintRgb is not null)
            throw new ArgumentException("A second pass does not go with a ControlNet: the hint has the size of the first picture.");

        if (mask is not null && (initImageRgb is null || mask.Width != width || mask.Height != height))
            throw new ArgumentException($"A mask needs a picture to start with, and its size ({width}x{height}).", nameof(mask));
        if (mask is not null && secondPass is not null)
            throw new ArgumentException("A second pass does not go with a mask: it would draw the kept part again.", nameof(secondPass));

        const int latC = 4;

        // 1. Text Conditioning:
        var condContext = EncodePrompt(prompt);

        // 2. Negative / Unconditional Conditioning:
        var uncondContext = EncodePrompt(negativePrompt ?? "");

        var pixels = Draw(initImageRgb, strength, height, width);
        if (secondPass is not null)
        {
            (var enlarged, width, height) = secondPass.Enlarge(pixels, width, height);
            pixels = Draw(enlarged, secondPass.Strength, height, width);
        }

        // One picture: from noise, or from a picture to start with.
        float[] Draw(float[]? initImageRgb, float strength, int height, int width)
        {
            int latH = height / 8, latW = width / 8;

            // 3. Scheduler & Initial Noise / Latent Setup:
            var scheduler = new EulerDiscreteScheduler(steps, schedulerType: schedulerType, timestepSpacing: timestepSpacing);
            int startStep = 0;
            float[] latent;
            Action<float[], float[], float>? hold = null;

            if (initImageRgb is not null)
            {
                using var vaeEnc = new VaeEncoder(_ownConverter ?? _weights, _vae.Device);
                var cleanLatent = vaeEnc.Encode(initImageRgb, height, width, latentChannels: 4, seed: seed);
                startStep = scheduler.StartStepFor(strength);
                var noise = scheduler.CreateUnitNoise(1, latC, latH, latW, seed);
                latent = scheduler.CreateNoisyLatent(cleanLatent, noise, startStep);
                hold = mask?.Hold(cleanLatent);
            }
            else
            {
                latent = scheduler.CreateInitialLatents(1, latC, latH, latW, seed);
            }

            // 4. Denoising loop with 2-pass CFG + ControlNet guidance:
            var imageOps = _unet.ImageOps;
            float[] Predict(float[] scaledLatent, float timestep, float[] context)
            {
                List<float[]>? downRes = null;
                float[]? midRes = null;
                List<CoreTensor>? downResGpu = null;
                CoreTensor? midResGpu = null;

                try
                {
                    if (controlNet is not null && controlHintRgb is not null)
                    {
                        if (imageOps is not null)
                        {
                            (downResGpu, midResGpu) = controlNet.ForwardGpuTensors(
                                scaledLatent, timestep, context, controlHintRgb, latH, latW, conditioningScale: controlStrength);
                        }
                        else
                        {
                            (downRes, midRes) = controlNet.Forward(
                                scaledLatent, timestep, context, controlHintRgb, latH, latW, conditioningScale: controlStrength);
                        }
                    }

                    return _unet.Forward(scaledLatent, timestep, context, latH, latW, downRes, midRes, downResGpu, midResGpu);
                }
                finally
                {
                    if (downResGpu is not null && imageOps is not null)
                    {
                        for (int i = 0; i < downResGpu.Count; i++)
                            imageOps.Free(downResGpu[i]);
                    }
                    if (midResGpu is not null && imageOps is not null)
                    {
                        imageOps.Free(midResGpu);
                    }
                }
            }

            var denoised = scheduler.Denoise(latent, (scaledLatent, timestep) =>
            {
                // CORRECTNESS FIX (2026-09-11): see the identical, more detailed comment in
                // SdxlPipeline.Generate -- this guidance<=0 branch previously returned the UNCOND
                // (negative/empty-prompt) pass, silently discarding the real prompt for SD-Turbo's own
                // actual recommended usage (guidance_scale=0.0). Verified against real diffusers
                // source: when CFG is off, the pipeline runs a single forward pass with the real COND
                // embedding, never the negative one -- `guidance==0` does not algebraically reduce to
                // "use uncond" in the real pipeline; CFG being off means no cond/uncond blend happens
                // at all, it directly runs cond. Running both passes at guidance==0/1 was still real,
                // avoidable waste (that part of the original perf reasoning was correct) -- only the
                // choice of WHICH single pass to keep was backwards.
                if (guidance <= 1f) return Predict(scaledLatent, timestep, condContext);

                // Each half has the ControlNet's answer to its own prompt (diffusers, stable-diffusion.cpp).
                var condPred = Predict(scaledLatent, timestep, condContext);
                var uncondPred = Predict(scaledLatent, timestep, uncondContext);
                return scheduler.CombineGuidance(condPred, uncondPred, guidance);
            }, progress, startStep: startStep, seed: seed, adjust: hold);

            // 5. Decode latent to RGB pixels via VAE:
            var drawn = _vae.Decode(denoised, latH, latW);
            return hold is null ? drawn : mask!.Join(initImageRgb!, drawn);
        }

        // 6. Optional Super-Resolution Upscaler (4x):
        int outWidth = width, outHeight = height;
        if (upscaler is not null)
        {
            var preUpscalePixels = pixels;
            var (up, uw, uh) = upscaler.Upscale(pixels, width, height);
            pixels = up; outWidth = uw; outHeight = uh;
            if (upscaleBlend < 1f)
            {
                var bicubic = DiffusionOps.UpsampleBicubic(preUpscalePixels, 3, height, width, outHeight, outWidth);
                pixels = DiffusionOps.BlendRgb(pixels, bicubic, upscaleBlend);
            }
        }

        // 7. Write to PNG:
        PngWriter.Write(outputPath, pixels, outWidth, outHeight);
    }

    public void Generate(ImageGenerationRequest request)
    {
        Generate(
            request.Prompt,
            negativePrompt: request.NegativePrompt,
            width: request.Width <= 0 ? 512 : request.Width,
            height: request.Height <= 0 ? 512 : request.Height,
            steps: request.Steps <= 0 ? 20 : request.Steps,
            guidance: request.Guidance == 1.0f ? DefaultGuidance : request.Guidance,
            seed: request.Seed,
            schedulerType: DiffusionSchedulerType.Euler,
            outputPath: request.OutputPath,
            progress: request.Progress,
            upscaler: request.Upscaler,
            upscaleBlend: request.UpscaleBlend);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _ahead?.Dispose();
            _uploads?.Dispose();
            _weights.Dispose();
            _unet.Dispose();
            _vae.Dispose();
        }
    }

    /// <summary>The whole prompt, 77 tokens at a time: rows of 768 for every block (stable-diffusion.cpp).</summary>
    private float[] EncodePrompt(string prompt) =>
        [.. _tokenizer.TokenizeChunks(prompt).SelectMany(tokens => _textEncoder.Encode(tokens).finalHidden)];
}
