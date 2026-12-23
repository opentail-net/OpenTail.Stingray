using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Diffusion.Flux2;

/// <summary>
/// Generation request for FLUX.2 (Klein &amp; Kontext).
/// </summary>
public sealed record Flux2GenerationRequest
{
    public required string Prompt { get; init; }
    /// <summary>
    /// Pictures the prompt refers to, each planar RGB (0..1) of <see cref="Width"/> x <see cref="Height"/>. With one, the prompt is an
    /// instruction to change it ("make it night"). Checked on Klein 4B.
    /// </summary>
    public IReadOnlyList<float[]>? ReferenceImagesRgb { get; init; }
    public int Width { get; init; } = 512;
    public int Height { get; init; } = 512;
    public int Steps { get; init; } = 20;
    public float Guidance { get; init; } = 3.5f;
    public int Seed { get; init; } = -1;
    public required string OutputPath { get; init; }
    public Action<int, int>? Progress { get; init; }
}

/// <summary>
/// High-level orchestration pipeline for FLUX.2 multi-reference and contextual image generation.
/// </summary>
public sealed class Flux2Pipeline : IDisposable
{
    private readonly Flux2DiT? _transformer;
    private readonly IWeightLoader? _ditWeights;
    private readonly GgufModel? _mistralModel;
    private readonly IForwardPass? _mistralForward;
    private readonly GgufTokenizer? _mistralTokenizer;
    private readonly IWeightLoader? _vaeWeights;
    private readonly IDisposable? _mistralBackend;
    private readonly IComputeBackend? _ditBackend;
    private readonly string? _ditPath;
    private readonly string? _mistralPath;
    private readonly string? _vaePath;
    private readonly Flux2Params _params;
    private readonly bool _sequential;
    private readonly Flux2KleinTextEncoder? _kleinEncoder;
    private string? _kleinPrompt;
    private float[]? _kleinEmbeds;
    private bool _disposed;

    private static float[]? s_diagPrevVelocity;

    public bool IsDisposed => _disposed;
    public Flux2Params Params => _params;

    /// <summary>Structural-only constructor (no real weights) -- unchanged, backs the existing
    /// conformance tests. <see cref="Generate"/> in this mode uses synthetic conditioning/decode.</summary>
    public Flux2Pipeline(Flux2Params? @params = null)
    {
        _params = @params ?? new Flux2Params();
        _transformer = new Flux2DiT(_params);
        _sequential = false;
    }

    private Flux2Pipeline(
        Flux2DiT transformer, IWeightLoader ditWeights,
        GgufModel mistralModel, IForwardPass mistralForward, GgufTokenizer mistralTokenizer, IDisposable? mistralBackend,
        IWeightLoader vaeWeights,
        IComputeBackend? ditBackend)
    {
        _transformer = transformer;
        _params = transformer.Params;
        _ditWeights = ditWeights;
        _mistralModel = mistralModel;
        _mistralForward = mistralForward;
        _mistralTokenizer = mistralTokenizer;
        _mistralBackend = mistralBackend;
        _vaeWeights = vaeWeights;
        _ditBackend = ditBackend;
        _sequential = false;
    }

    private Flux2Pipeline(
        Flux2DiT transformer, IWeightLoader ditWeights, IWeightLoader vaeWeights,
        IComputeBackend? ditBackend, Flux2KleinTextEncoder kleinEncoder)
    {
        _transformer = transformer;
        _params = transformer.Params;
        _ditWeights = ditWeights;
        _vaeWeights = vaeWeights;
        _ditBackend = ditBackend;
        _kleinEncoder = kleinEncoder;
        _sequential = false;
    }

    private Flux2Pipeline(
        string ditPath, string mistralPath, string vaePath,
        Flux2Params @params,
        IComputeBackend? ditBackend)
    {
        _ditPath = ditPath;
        _mistralPath = mistralPath;
        _vaePath = vaePath;
        _params = @params;
        _ditBackend = ditBackend;
        _sequential = true;
    }

    /// <summary>
    /// Loads a real FLUX.2 pipeline: real DiT weights (GGUF), real Mistral-Small-24B text encoder
    /// (GGUF), and real VAE (safetensors). See docs/087 for the full architecture derivation --
    /// all three components independently verified against real weights before this wiring.
    ///
    /// <paramref name="ditBackend"/> (optional): when a real GPU backend (e.g. `VulkanBackend`) is
    /// passed, the DiT's 8 double-stream blocks run on GPU (docs/091, real correctness-verified,
    /// wired 2026-09-19) -- the 48 single-stream blocks and everything else stay on the existing
    /// CPU path (memory-budget reasons, see docs/091). Defaults to CPU-only (`null`) if omitted.
    ///
    /// <paramref name="sequential"/> (defaults to true): executes text conditioning, DiT generation,
    /// and VAE decoding as sequential staged passes, disposing and releasing each model before loading
    /// the next. This cuts peak memory usage roughly in half (never holding the 14GB Mistral and 17GB DiT
    /// concurrently in RAM). Set to false to keep all models resident simultaneously.
    /// </summary>
    public static Flux2Pipeline Load(
        string ditPath, string mistralPath, string vaePath,
        Flux2Params? @params = null,
        IComputeBackend? ditBackend = null,
        bool sequential = true)
    {
        var p = @params ?? new Flux2Params();
        if (sequential)
        {
            return new Flux2Pipeline(ditPath, mistralPath, vaePath, p, ditBackend);
        }

        var ditWeights = GgufWeightLoader.Open(ditPath);
        var transformer = new Flux2DiT(ditWeights, p);

        var mistralModel = GgufModel.Open(mistralPath);
        var hp = ArchitectureModelResolver.ResolveHyperparams(mistralModel);
        var tokenizer = GgufTokenizer.FromGgufModel(mistralModel);
        IDisposable? mistralBackend = null;
        IForwardPass mistralForward;
        if (ditBackend is VulkanBackend vb)
        {
            mistralForward = new Engine.GpuForwardPass(mistralModel, vb, hp, maxContextLength: 512);
        }
        else
        {
            var cpu = new Cpu.CpuBackend();
            mistralBackend = cpu;
            mistralForward = new Engine.ForwardPass(mistralModel, cpu, hp);
        }

        var vaeWeights = SafetensorsLoader.Open(vaePath);

        return new Flux2Pipeline(transformer, ditWeights, mistralModel, mistralForward, tokenizer, mistralBackend, vaeWeights, ditBackend);
    }

    /// <summary>
    /// Loads a real FLUX.2 Klein 4B pipeline: the DiT from the root single-file checkpoint (BFL tensor names, BF16,
    /// read by <see cref="Flux2DiT"/> with <see cref="Flux2Params.Klein4B"/>), the Qwen3-4B text encoder from the
    /// repository's <c>text_encoder/</c> and <c>tokenizer/</c> folders, and the VAE (same tensor names and shapes as
    /// the FLUX.2 VAE, stored as BF16). Klein is step-distilled, so Generate runs one transformer pass per step.
    /// </summary>
    public static Flux2Pipeline LoadKlein(
        string ditSafetensorsPath, string textEncoderDir, string tokenizerDir, string vaePath,
        IComputeBackend? ditBackend = null)
    {
        var ditWeights = SafetensorsLoader.Open(ditSafetensorsPath);
        var transformer = new Flux2DiT(ditWeights, Flux2Params.Klein4B);
        var vaeWeights = SafetensorsLoader.Open(vaePath);
        var encoder = new Flux2KleinTextEncoder(textEncoderDir, tokenizerDir);
        return new Flux2Pipeline(transformer, ditWeights, vaeWeights, ditBackend, encoder);
    }

    /// <summary>
    /// Generates an image conditioned on prompt and optional reference images.
    /// </summary>
    public float[] Generate(Flux2GenerationRequest request)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        if (request.ReferenceImagesRgb is { Count: > 0 } references)
        {
            if (_vaeWeights is null && _vaePath is null)
                throw new NotSupportedException("FLUX.2 reference images need the VAE, and this pipeline was made without weights.");
            foreach (float[] picture in references)
                if (picture.Length != checked(3 * request.Width * request.Height))
                    throw new ArgumentException($"A reference image has {picture.Length / 3} pixels, not {request.Width}x{request.Height}.");
        }
        if (request.Width < 16 || request.Height < 16 || request.Width % 16 != 0 || request.Height % 16 != 0)
            throw new ArgumentException($"FLUX.2 pictures need a width and height that are multiples of 16 (got {request.Width}x{request.Height}).");

        int patchW = request.Width / 16;
        int patchH = request.Height / 16;
        int nTargetTokens = patchW * patchH;
        int inChannels = _params.InChannels;

        // 1. Build Target 4D Position Grid (t, h, w, l), per the real BFL scheme
        //    (examples/flux2/src/flux2/sampling.py's prc_img): t=image index (0 for the
        //    target/generated image), h/w=patch row/col, l=0 (dummy -- l is only meaningful for
        //    text tokens, see nTxt positions below).
        var targetPositions = new int[nTargetTokens * 4];
        int idx = 0;
        for (int y = 0; y < patchH; y++)
        {
            for (int x = 0; x < patchW; x++)
            {
                targetPositions[idx * 4 + 0] = 0; // t: target image index = 0
                targetPositions[idx * 4 + 1] = y; // h
                targetPositions[idx * 4 + 2] = x; // w
                targetPositions[idx * 4 + 3] = 0; // l: dummy for image tokens
                idx++;
            }
        }

        // 2. Reference images: the target's grid again, at time 10 for the first picture, 20 for the second, and so on.
        List<float[]>? refLatents = EncodeReferences(request);
        List<int[]>? refPositions = null;
        if (refLatents is not null)
        {
            refPositions = [];
            for (int r = 0; r < refLatents.Count; r++)
            {
                var positions = (int[])targetPositions.Clone();
                for (int i = 0; i < nTargetTokens; i++) positions[i * 4] = 10 * (r + 1);
                refPositions.Add(positions);
            }
        }

        // 3. Initialize Target Gaussian Latents
        var rng = request.Seed >= 0 ? new Random(request.Seed) : new Random();
        var targetLatent = SampleGaussian(nTargetTokens * inChannels, rng);
        // Parity: stable-diffusion.cpp's SD_DUMP_NOISE_PATH noise is channel-major [128, tokens]; ours is token-major.
        int nTokNoise = nTargetTokens, chNoise = inChannels;
        DiffusionParityHooks.TryLoadNoise("STINGRAY_FLUX2_INJECT_NOISE_PATH", targetLatent, chw =>
        {
            var tm = new float[chw.Length];
            for (int c = 0; c < chNoise; c++)
                for (int i = 0; i < nTokNoise; i++) tm[i * chNoise + c] = chw[c * nTokNoise + i];
            return tm;
        });

        // 4. Text Embeddings -- real Mistral-Small-24B conditioning when real weights are loaded
        //    (Flux2TextConditioning.Encode, docs/087); synthetic fallback for the structural-only
        //    constructor. Text token positions per the real scheme (prc_txt): t=0/h=0/w=0 (dummy),
        //    l=sequential index -- the only axis that varies for text.
        int nTxt;
        float[] txtEmbeds;
        if (_kleinEncoder is not null)
        {
            // FLUX.2 Klein: Qwen3-4B hidden states at layers 9, 18 and 27, all 512 positions (padding included),
            // as the DiT consumes them (see Flux2KleinTextEncoder).
            // The last prompt's rows are kept: another seed of the same prompt then skips the encoder.
            if (_kleinPrompt != request.Prompt)
            {
                _kleinEmbeds = _kleinEncoder.Encode(request.Prompt);
                _kleinPrompt = request.Prompt;
            }
            txtEmbeds = _kleinEmbeds!;
            nTxt = Flux2KleinTextEncoder.MaxSequenceLength;
        }
        else if (_sequential && _mistralPath != null)
        {
            using (var mistralModel = GgufModel.Open(_mistralPath))
            {
                var hp = ArchitectureModelResolver.ResolveHyperparams(mistralModel);
                // Only hidden_states up to the last tap (layer 29 of Mistral-Small's 40) are used, so
                // truncate the trunk: layers 30-39 are never loaded or run.
                hp = hp with { NumLayers = Math.Min(hp.NumLayers, Flux2TextConditioning.TapLayers.Max() + 1) };
                var tokenizer = GgufTokenizer.FromGgufModel(mistralModel);
                // Diagnostic switch (opt-in): keep the Mistral text encoder on the CPU even when the DiT runs on Vulkan.
                bool textOnGpu = _ditBackend is VulkanBackend && Environment.GetEnvironmentVariable("STINGRAY_FLUX2_TEXT_ON_CPU") != "1";
                if (textOnGpu && _ditBackend is VulkanBackend vb)
                {
                    using var mistralForward = new Engine.GpuForwardPass(mistralModel, vb, hp, maxContextLength: 512);
                    (txtEmbeds, nTxt) = Flux2TextConditioning.Encode(mistralForward, tokenizer, request.Prompt);
                }
                else
                {
                    using var mistralBackend = new Cpu.CpuBackend();
                    using var mistralForward = new Engine.ForwardPass(mistralModel, mistralBackend, hp);
                    (txtEmbeds, nTxt) = Flux2TextConditioning.Encode(mistralForward, tokenizer, request.Prompt);
                }
            }
            GC.Collect();
        }
        else if (_mistralForward != null && _mistralTokenizer != null)
        {
            (txtEmbeds, nTxt) = Flux2TextConditioning.Encode(_mistralForward, _mistralTokenizer, request.Prompt);
        }
        else
        {
            nTxt = 64;
            txtEmbeds = new float[nTxt * Params.ContextInDim];
        }
        DiffusionParityHooks.DumpToFile("STINGRAY_FLUX2_DUMP_COND_PATH", txtEmbeds);
        var txtPositions = new int[nTxt * 4];
        for (int i = 0; i < nTxt; i++)
        {
            txtPositions[i * 4 + 0] = 0;
            txtPositions[i * 4 + 1] = 0;
            txtPositions[i * 4 + 2] = 0;
            txtPositions[i * 4 + 3] = i; // l: sequential text position
        }
        var pooledEmbed = Array.Empty<float>(); // FLUX.2 has no CLIP pooled conditioning at all (VecInDim=0, see Flux2Params.cs)

        // 5. Flow-Matching Integration Loop -- real FLUX.2 schedule (docs/087, confirmed 2026-09-18
        //    against examples/flux2/src/flux2/sampling.py's real get_schedule/compute_empirical_mu/
        //    generalized_time_snr_shift).
        int steps = Math.Max(1, request.Steps);
        int imageSeqLen = nTargetTokens;
        var timesteps = Flux2Schedule.GetSchedule(steps, imageSeqLen);

        if (_sequential && _ditPath != null)
        {
            using (var ditWeights = GgufWeightLoader.Open(_ditPath))
            using (var transformer = new Flux2DiT(ditWeights, _params))
            {
                if (_ditBackend is VulkanBackend vb && vb is IVisionOpsBackend visionOps
                    && refLatents is null // the all-GPU pass takes no reference tokens
                    && Environment.GetEnvironmentVariable("STINGRAY_FLUX2_GPU_SINGLE_BLOCKS") == "1")
                {
                    using var targetLatentGpu = vb.Upload(targetLatent, TensorShape.D2(nTargetTokens, inChannels));

                    for (int step = 0; step < steps; step++)
                    {
                        float t = timesteps[step];
                        float nextT = timesteps[step + 1];
                        float dt = nextT - t;

                        var velGpu = transformer.ForwardGpu(
                            targetLatentGpu, targetPositions,
                            txtEmbeds, txtPositions,
                            t * 1000.0f, request.Guidance,
                            vb);

                        visionOps.FluxEulerStep(targetLatentGpu, velGpu, dt, nTargetTokens * inChannels);

                        request.Progress?.Invoke(step + 1, steps);
                    }

                    vb.Download(targetLatentGpu, targetLatent);
                }
                else
                {
                    for (int step = 0; step < steps; step++)
                    {
                        float t = timesteps[step];
                        float nextT = timesteps[step + 1];
                        float dt = nextT - t;

                        var v = transformer.Forward(
                            targetLatent, targetPositions,
                            refLatents, refPositions,
                            txtEmbeds, txtPositions,
                            pooledEmbed,
                            t * 1000.0f, request.Guidance,
                            _ditBackend);

                        if (Environment.GetEnvironmentVariable("STINGRAY_FLUX2_STEP_LOG") == "1")
                        {
                            // Diagnostic (opt-in): per-step scalars for locating where a multi-step run leaves the expected range.
                            double lr = 0, vr = 0, vm = 0;
                            foreach (float x in targetLatent) lr += (double)x * x;
                            foreach (float x in v) { vr += (double)x * x; vm += x; }
                            vm /= v.Length;
                            double vs = 0;
                            foreach (float x in v) vs += (x - vm) * (x - vm);
                            double dotPrev = 0, nPrev = 0, nCur = 0;
                            if (s_diagPrevVelocity is not null && s_diagPrevVelocity.Length == v.Length)
                            {
                                for (int q = 0; q < v.Length; q++) { dotPrev += (double)v[q] * s_diagPrevVelocity[q]; nPrev += (double)s_diagPrevVelocity[q] * s_diagPrevVelocity[q]; nCur += (double)v[q] * v[q]; }
                            }
                            double cosPrev = nPrev > 0 ? dotPrev / (Math.Sqrt(nPrev) * Math.Sqrt(nCur)) : double.NaN;
                            s_diagPrevVelocity = (float[])v.Clone();
                            Console.WriteLine($"[Flux2Step] step {step} t={t:F4} next={nextT:F4} dt={dt:F4} latentRms={Math.Sqrt(lr / targetLatent.Length):F4} velRms={Math.Sqrt(vr / v.Length):F4} velMean={vm:F5} velStd={Math.Sqrt(vs / v.Length):F4} cosToPrevVel={cosPrev:F4}");
                        }
                        for (int i = 0; i < targetLatent.Length; i++)
                        {
                            targetLatent[i] += dt * v[i];
                        }

                        request.Progress?.Invoke(step + 1, steps);
                    }
                }
            }
            GC.Collect();
        }
        else
        {
            if (_ditBackend is VulkanBackend vb && vb is IVisionOpsBackend visionOps
                && refLatents is null // the all-GPU pass takes no reference tokens
                && Environment.GetEnvironmentVariable("STINGRAY_FLUX2_GPU_SINGLE_BLOCKS") == "1")
            {
                using var targetLatentGpu = vb.Upload(targetLatent, TensorShape.D2(nTargetTokens, inChannels));

                for (int step = 0; step < steps; step++)
                {
                    float t = timesteps[step];
                    float nextT = timesteps[step + 1];
                    float dt = nextT - t;

                    var velGpu = _transformer!.ForwardGpu(
                        targetLatentGpu, targetPositions,
                        txtEmbeds, txtPositions,
                        t * 1000.0f, request.Guidance,
                        vb);

                    visionOps.FluxEulerStep(targetLatentGpu, velGpu, dt, nTargetTokens * inChannels);

                    request.Progress?.Invoke(step + 1, steps);
                }

                vb.Download(targetLatentGpu, targetLatent);
            }
            else
            {
                for (int step = 0; step < steps; step++)
                {
                    float t = timesteps[step];
                    float nextT = timesteps[step + 1];
                    float dt = nextT - t;

                    var v = _transformer!.Forward(
                        targetLatent, targetPositions,
                        refLatents, refPositions,
                        txtEmbeds, txtPositions,
                        pooledEmbed,
                        t * 1000.0f, request.Guidance,
                        _ditBackend);

                    if (Environment.GetEnvironmentVariable("STINGRAY_FLUX2_STEP_LOG") == "1")
                    {
                        // Diagnostic (opt-in): per-step scalars for locating where a multi-step run leaves the expected range.
                        double lr = 0, vr = 0, vm = 0;
                        foreach (float x in targetLatent) lr += (double)x * x;
                        foreach (float x in v) { vr += (double)x * x; vm += x; }
                        vm /= v.Length;
                        double vs = 0;
                        foreach (float x in v) vs += (x - vm) * (x - vm);
                        Console.WriteLine($"[Flux2Step] step {step} t={t:F4} next={nextT:F4} dt={dt:F4} latentRms={Math.Sqrt(lr / targetLatent.Length):F4} velRms={Math.Sqrt(vr / v.Length):F4} velMean={vm:F5} velStd={Math.Sqrt(vs / v.Length):F4}");
                    }
                    for (int i = 0; i < targetLatent.Length; i++)
                    {
                        targetLatent[i] += dt * v[i];
                    }

                    request.Progress?.Invoke(step + 1, steps);
                }
            }
        }

        // 6. Decode Latent to RGB -- real VAE (Flux2Vae + VaeDecoder, docs/087) when real weights
        //    are loaded; synthetic channel-repeat fallback for the structural-only constructor.
        int pixelCount = request.Width * request.Height;
        float[] rgb;
        if (_sequential && _vaePath != null)
        {
            var chw = new float[nTargetTokens * inChannels];
            for (int i = 0; i < nTargetTokens; i++)
                for (int c = 0; c < inChannels; c++)
                    chw[c * nTargetTokens + i] = targetLatent[i * inChannels + c];
            DiffusionParityHooks.DumpToFile("STINGRAY_FLUX2_DUMP_LATENT_PATH", chw);

            using (var vaeWeights = SafetensorsLoader.Open(_vaePath))
            {
                var runningMean = vaeWeights.ReadF32("bn.running_mean");
                var runningVar = vaeWeights.ReadF32("bn.running_var");
                var (rawLatent, latH, latW) = Flux2Vae.UnnormalizeAndUnshuffle(chw, patchH, patchW, runningMean, runningVar);

                using var vae = new VaeDecoder(vaeWeights, _ditBackend);
                rgb = vae.Decode(rawLatent, latH, latW, scaleOverride: 1f, shiftOverride: 0f);
            }
            GC.Collect();
        }
        else if (_vaeWeights != null)
        {
            // targetLatent is token-major [nTarget, 128]; Flux2Vae needs channel-major [128, h, w].
            var chw = new float[nTargetTokens * inChannels];
            for (int i = 0; i < nTargetTokens; i++)
                for (int c = 0; c < inChannels; c++)
                    chw[c * nTargetTokens + i] = targetLatent[i * inChannels + c];

            var runningMean = _vaeWeights.ReadF32("bn.running_mean");
            var runningVar = _vaeWeights.ReadF32("bn.running_var");
            var (rawLatent, latH, latW) = Flux2Vae.UnnormalizeAndUnshuffle(chw, patchH, patchW, runningMean, runningVar);

            // The pipeline keeps the weights for its next picture.
            using var vae = new VaeDecoder(_vaeWeights, _ditBackend, ownsLoader: false);
            rgb = vae.Decode(rawLatent, latH, latW, scaleOverride: 1f, shiftOverride: 0f);
        }
        else
        {
            rgb = new float[pixelCount * 3];
            for (int p = 0; p < pixelCount * 3; p++)
                rgb[p] = Math.Clamp(targetLatent[p % targetLatent.Length] * 0.5f + 0.5f, 0f, 1f);
        }

        // 7. Save Image
        if (!string.IsNullOrEmpty(request.OutputPath))
        {
            var dir = Path.GetDirectoryName(request.OutputPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }

            PngWriter.Write(request.OutputPath, rgb, request.Width, request.Height);
        }

        return rgb;
    }

    /// <summary>The request's reference pictures as the transformer's tokens, or null when there are none.</summary>
    private List<float[]>? EncodeReferences(Flux2GenerationRequest request)
    {
        if (request.ReferenceImagesRgb is not { Count: > 0 } pictures) return null;
        using var opened = _vaeWeights is null ? SafetensorsLoader.Open(_vaePath!) : null;
        IWeightLoader weights = _vaeWeights ?? opened!;
        var mean = weights.ReadF32("bn.running_mean");
        var variance = weights.ReadF32("bn.running_var");
        using var encoder = new VaeEncoder(weights);
        return pictures.Select(rgb => Flux2Vae.ShuffleAndNormalize(
            encoder.Encode(rgb, request.Height, request.Width, latentChannels: mean.Length / 4, scaleOverride: 1f),
            request.Height / 8, request.Width / 8, mean, variance)).ToList();
    }

    private static float[] SampleGaussian(int count, Random rng)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            float u1 = Math.Max(1e-7f, rng.NextSingle());
            float u2 = rng.NextSingle();
            float r = MathF.Sqrt(-2.0f * MathF.Log(u1));
            float theta = 2.0f * MathF.PI * u2;

            arr[i] = r * MathF.Cos(theta);
            if (i + 1 < count)
            {
                arr[i + 1] = r * MathF.Sin(theta);
            }
        }
        return arr;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _transformer?.Dispose();
        _mistralForward?.Dispose();
        _mistralBackend?.Dispose();
        _mistralModel?.Dispose();
        _kleinEncoder?.Dispose();
        (_ditWeights as IDisposable)?.Dispose();
        (_vaeWeights as IDisposable)?.Dispose();
    }
}
