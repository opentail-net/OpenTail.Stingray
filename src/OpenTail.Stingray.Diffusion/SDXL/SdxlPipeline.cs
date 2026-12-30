using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Diffusion.SDXL;

/// <summary>
/// Native C# Stable Diffusion XL (SDXL) end-to-end inference pipeline.
/// Reference: stable-diffusion.cpp:src/stable-diffusion.cpp:sd_type_t::SDXL
/// </summary>
public sealed class SdxlPipeline : IDiffusionPipeline
{
    private readonly IWeightLoader _weights;
    private readonly ClipTokenizer _clipTokenizer;
    private readonly ClipLEncoder _clipL;
    private readonly OpenClipGEncoder _clipG;
    private readonly SdxlUNet2DConditionModel _unet;
    private readonly VaeDecoder _vae;

    /// <summary>
    /// SDXL's own VAE scaling factor (its <c>vae/config.json</c>; stable-diffusion.cpp <c>auto_encoder_kl.hpp</c>). The VAE classes default to
    /// SD 1.5's 0.18215 for four channels, which made every SDXL picture too flat until 2026-12-22.
    /// </summary>
    internal const float VaeScalingFactor = 0.13025f;
    private bool _disposed;
    private ModelReadAhead? _ahead;
    private UploadsAhead? _uploads;

    public string Architecture => "SDXL";

    public SdxlPipeline(
        IWeightLoader weights,
        ClipTokenizer clipTokenizer,
        ClipLEncoder clipL,
        OpenClipGEncoder clipG,
        SdxlUNet2DConditionModel unet,
        VaeDecoder vae)
    {
        _weights = weights;
        _clipTokenizer = clipTokenizer;
        _clipL = clipL;
        _clipG = clipG;
        _unet = unet;
        _vae = vae;
    }

    /// <summary>SDXL base's guidance when none is given: calmer skin and colours than the customary 7.5 (owner, 2026-12-24).</summary>
    public const float DefaultGuidance = 5f;

    /// <summary>Classifier-free guidance is enabled only above one, as in diffusers.</summary>
    internal static bool UsesGuidance(float guidance) => guidance > 1f;

    /// <param name="loras">Add-ons to work into the weights (<see cref="LoraWeights"/>).</param>
    public static SdxlPipeline Load(string modelPath, string? tokenizerPath = null, IComputeBackend? backend = null, IReadOnlyList<LoraFile>? loras = null)
    {
        IWeightLoader weights = LoraWeights.OpenCheckpoint(modelPath, loras);

        // Only once the file is known to open. A failure below leaves the thread to end by itself.
        var ahead = ModelReadAhead.Start((modelPath, null));

        tokenizerPath ??= ClipTokenizer.FileFor(modelPath);

        var tokenizer = ClipTokenizer.FromFile(tokenizerPath);

        var clipLLoader = new PrefixWeightLoader(weights, "conditioner.embedders.0.transformer.");
        if (weights.Contains("text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight"))
            clipLLoader = new PrefixWeightLoader(weights, "text_encoders.clip_l.transformer.");
        var clipL = new ClipLEncoder(clipLLoader);

        var clipGLoader = new PrefixWeightLoader(weights, "conditioner.embedders.1.model.");
        if (weights.Contains("text_encoders.clip_g.transformer.text_model.embeddings.token_embedding.weight"))
            clipGLoader = new PrefixWeightLoader(weights, "text_encoders.clip_g.transformer.");
        var clipG = new OpenClipGEncoder(clipGLoader);

        var unetLoader = new PrefixWeightLoader(weights, "model.diffusion_model.");
        var unet = new SdxlUNet2DConditionModel(unetLoader, prefix: "", backend: backend);

        var vaeLoader = new PrefixWeightLoader(weights, "first_stage_model.");
        var vae = new VaeDecoder(vaeLoader, backend: backend);

        return new SdxlPipeline(weights, tokenizer, clipL, clipG, unet, vae)
        {
            _ahead = ahead,
            _uploads = UploadsAhead.Start(backend, [.. unet.GpuUploads(), vae.EnsureGpuResident]),   // while the prompt is read
        };
    }

    public void Generate(
        string prompt,
        string? negativePrompt = null,
        int width = 1024,
        int height = 1024,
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
        TimestepSpacing timestepSpacing = TimestepSpacing.Linspace,
        Action<string>? log = null,
        SecondPass? secondPass = null,
        InpaintMask? mask = null,
        int clipSkip = 1,
        int stepsOffset = 0)
    {
        if (width % 8 != 0 || height % 8 != 0)
            throw new ArgumentException($"Width and height must be divisible by 8 (got {width}x{height})");

        if (mask is not null && (initImageRgb is null || mask.Width != width || mask.Height != height))
            throw new ArgumentException($"A mask needs a picture to start with, and its size ({width}x{height}).", nameof(mask));
        if (mask is not null && secondPass is not null)
            throw new ArgumentException("A second pass does not go with a mask: it would draw the kept part again.", nameof(secondPass));

        const int latC = 4;

        // Perf visibility (2026-09-11): stage-level timing wired to the CLI's -v flag, added
        // while chasing SDXL-Turbo's fixed-overhead-vs-per-step cost split. On the first call
        // against a given checkpoint, CachedWeightReader lazily reads+caches each tensor from disk
        // on FIRST access -- so whichever stage touches a given weight first (usually text
        // encoding, then the first UNet step) absorbs a real, one-time disk/dequant cost that
        // later steps don't pay. Splitting stages out makes that visible instead of guessed from
        // a linear steps-vs-wall-time extrapolation (which conflates cold-cache cost with real
        // per-step compute).
        var stageSw = log is not null ? System.Diagnostics.Stopwatch.StartNew() : null;
        void LogStage(string name)
        {
            if (stageSw is null) return;
            log!($"[SDXL] {name}: {stageSw.Elapsed.TotalSeconds:F2}s");
            stageSw.Restart();
        }

        // 1. Dual text conditioning (CLIP-L [77, 768] + OpenCLIP-bigG [77, 1280] -> [77, 2048])
        // Real bug found and fixed 2026-09-21 (found while auditing ClipLEncoder for the SD3.5
        // composition-bug investigation): SDXL's real reference (`StableDiffusionXLPipeline.
        // encode_prompt`) uses `hidden_states[-2]` (penultimate, pre-final-LayerNorm) for BOTH
        // CLIP-L and CLIP-G -- this call site was taking CLIP-L's FINAL hidden state (the first
        // tuple element), the same asymmetry ClipLEncoder itself had internally, now fixed there.
        SdxlClipSkip.Validate(clipSkip, nameof(clipSkip));
        var (condContext, condPooledG) = EncodePrompt(prompt, clipSkip);

        float[]? uncondContext = null;
        float[]? uncondPooledG = null;
        if (UsesGuidance(guidance))
        {
            if (string.IsNullOrEmpty(negativePrompt))
            {
                // No negative prompt is all zeros for SDXL, not the encoding of "" (diffusers force_zeros_for_empty_prompt).
                uncondContext = new float[condContext.Length];
                uncondPooledG = new float[condPooledG.Length];
            }
            else
            {
                (uncondContext, uncondPooledG) = EncodePrompt(negativePrompt, clipSkip);
            }
            LogStage("Text encode (CLIP-L + CLIP-G, cond + uncond)");
        }
        else
        {
            LogStage("Text encode (CLIP-L + CLIP-G, cond only)");
        }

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
            var condAddEmbeds = BuildAddEmbeddings(condPooledG, height, width, 0, 0, height, width);
            var uncondAddEmbeds = uncondPooledG is null ? null : BuildAddEmbeddings(uncondPooledG, height, width, 0, 0, height, width);
            stageSw?.Restart();

            // 3. Scheduler & Noise
            var scheduler = new EulerDiscreteScheduler(steps, schedulerType: schedulerType, timestepSpacing: timestepSpacing, stepsOffset: stepsOffset);
            int startStep = 0;
            float[] latent;
            Action<float[], float[], float>? hold = null;

            if (initImageRgb is not null)
            {
                using var vaeEnc = new VaeEncoder(_weights, _vae.Device);
                var cleanLatent = vaeEnc.Encode(initImageRgb, height, width, latentChannels: 4, seed: seed, scaleOverride: VaeScalingFactor);
                startStep = scheduler.StartStepFor(strength);
                var noise = scheduler.CreateUnitNoise(1, latC, latH, latW, seed);
                latent = scheduler.CreateNoisyLatent(cleanLatent, noise, startStep);
                hold = mask?.Hold(cleanLatent);
                LogStage("Picture read in");
            }
            else
            {
                latent = scheduler.CreateInitialLatents(1, latC, latH, latW, seed);
            }

            // 4. Denoising loop
            stageSw?.Restart();
            Action<int, int>? wrappedProgress = progress;
            if (stageSw is not null)
            {
                wrappedProgress = (step, total) =>
                {
                    LogStage($"Denoise step {step}/{total}");
                    progress?.Invoke(step, total);
                };
            }
            var denoised = scheduler.Denoise(latent, (scaledLatent, timestep) =>
            {
                // CORRECTNESS FIX (2026-09-11, found by comparing against a real built
                // stable-diffusion.cpp reference run -- our output was a generic, prompt-ignoring
                // scene while sd.cpp's was correctly "a red apple on a wooden table" for the exact
                // same prompt/seed/config): this branch previously returned the UNCOND (negative/
                // empty-prompt) pass at guidance<=0, silently discarding the user's real prompt for
                // SDXL-Turbo's own actual recommended usage (guidance_scale=0.0). Verified against
                // real diffusers source (pipeline_stable_diffusion_xl.py:1148-1149,1202-1225):
                // `do_classifier_free_guidance` is False for guidance_scale<=1, and in that case the
                // pipeline runs a SINGLE forward pass with `prompt_embeds` -- which is the real COND
                // embedding, never concatenated with the negative one when CFG is off. The uncond
                // branch is never used at all when CFG is disabled; `negative_prompt` has no effect.
                // `uncond + guidance*(cond-uncond)` is the right algebraic reduction AT guidance==1
                // (below), but guidance==0 doesn't reduce to "use uncond" in the real pipeline -- CFG
                // being off means the whole cond/uncond blend doesn't happen; it directly runs cond.
                if (!UsesGuidance(guidance))
                    return _unet.Forward(scaledLatent, timestep, condContext, condAddEmbeds, latH, latW);

                var condPred = _unet.Forward(scaledLatent, timestep, condContext, condAddEmbeds, latH, latW);
                var uncondPred = _unet.Forward(scaledLatent, timestep, uncondContext!, uncondAddEmbeds!, latH, latW);
                return scheduler.CombineGuidance(condPred, uncondPred, guidance);
            }, wrappedProgress, startStep: startStep, seed: seed, adjust: hold);

            // 5. VAE Decode
            stageSw?.Restart();
            var drawn = _vae.Decode(denoised, latH, latW, scaleOverride: 1f / VaeScalingFactor, shiftOverride: 0f);
            LogStage("VAE decode");
            return hold is null ? drawn : mask!.Join(initImageRgb!, drawn);
        }

        // 6. Optional Upscaler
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

        PngWriter.Write(outputPath, pixels, outWidth, outHeight);
    }

    /// <summary>The whole prompt, 77 tokens at a time: rows of 2048 for every block, and the pooled vector of the first (stable-diffusion.cpp).</summary>
    private (float[] Context, float[] Pooled) EncodePrompt(string prompt, int clipSkip)
    {
        var rows = new List<float[]>();
        float[]? pooled = null;
        foreach (int[] tokens in _clipTokenizer.TokenizeChunks(prompt))
        {
            var (_, hiddenL, _) = _clipL.Encode(tokens, clipSkip);
            var (hiddenG, pooledG) = _clipG.Encode(tokens, clipSkip);
            pooled ??= pooledG;
            rows.Add(ConcatContext(hiddenL, hiddenG));
        }
        return (rows.Count == 1 ? rows[0] : [.. rows.SelectMany(r => r)], pooled!);
    }

    private static float[] ConcatContext(float[] hiddenL, float[] hiddenG)
    {
        // Concatenate [77, 768] + [77, 1280] -> [77, 2048]
        int seqLen = 77;
        int dimL = 768;
        int dimG = 1280;
        int outDim = dimL + dimG;
        var concat = new float[seqLen * outDim];

        for (int i = 0; i < seqLen; i++)
        {
            Array.Copy(hiddenL, i * dimL, concat, i * outDim, dimL);
            Array.Copy(hiddenG, i * dimG, concat, i * outDim + dimL, dimG);
        }
        return concat;
    }

    public static float[] BuildAddEmbeddings(float[] pooledText, int origH, int origW, int cropTop, int cropLeft, int targetH, int targetW)
    {
        // SDXL addition condition vector layout: [pooledText(1280), origH(256), origW(256), cropTop(256), cropLeft(256), targetH(256), targetW(256)] = 2816
        var addEmbed = new float[1280 + 6 * 256];
        Array.Copy(pooledText, 0, addEmbed, 0, Math.Min(1280, pooledText.Length));

        int offset = 1280;
        AppendFourierEmbedding(addEmbed, offset + 0 * 256, origH, 256);
        AppendFourierEmbedding(addEmbed, offset + 1 * 256, origW, 256);
        AppendFourierEmbedding(addEmbed, offset + 2 * 256, cropTop, 256);
        AppendFourierEmbedding(addEmbed, offset + 3 * 256, cropLeft, 256);
        AppendFourierEmbedding(addEmbed, offset + 4 * 256, targetH, 256);
        AppendFourierEmbedding(addEmbed, offset + 5 * 256, targetW, 256);

        return addEmbed;
    }

    private static void AppendFourierEmbedding(float[] dst, int dstOffset, float val, int dim)
    {
        int half = dim / 2;
        float factor = 10000.0f;
        for (int i = 0; i < half; i++)
        {
            float freq = MathF.Exp(-MathF.Log(factor) * i / half);
            dst[dstOffset + i] = MathF.Cos(val * freq);
            dst[dstOffset + half + i] = MathF.Sin(val * freq);
        }
    }

    public void Generate(ImageGenerationRequest request)
    {
        Generate(
            request.Prompt,
            negativePrompt: request.NegativePrompt,
            width: request.Width <= 0 ? 1024 : request.Width,
            height: request.Height <= 0 ? 1024 : request.Height,
            steps: request.Steps <= 0 ? 20 : request.Steps,
            guidance: request.Guidance == 1.0f ? DefaultGuidance : request.Guidance,
            seed: request.Seed,
            schedulerType: DiffusionSchedulerType.Euler,
            outputPath: request.OutputPath,
            progress: request.Progress,
            upscaler: request.Upscaler,
            upscaleBlend: request.UpscaleBlend,
            clipSkip: request.ClipSkip);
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
}

