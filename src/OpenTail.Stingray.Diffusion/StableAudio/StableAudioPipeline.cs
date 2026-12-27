using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.TextEncoders;

namespace OpenTail.Stingray.Diffusion.StableAudio;

/// <summary>
/// Generation request for Stable Audio 3. Supply either <see cref="Prompt"/> (a raw string,
/// tokenized internally by <see cref="StableAudioPipeline"/>'s real T5Gemma tokenizer) or
/// <see cref="PromptTokenIds"/> directly (pre-tokenized, for callers with their own tokenization or
/// tests) -- exactly one must be set. Either way, ids are padded/truncated to 256 tokens internally,
/// with padding rows replaced by the real T5GemmaConditioner's learned padding embedding, matching
/// `padding_mode="learned"`.
/// </summary>
public sealed record StableAudioRequest
{
    public string? Prompt { get; init; }
    public int[]? PromptTokenIds { get; init; }
    public float DurationSeconds { get; init; } = 10.0f;
    public int Steps { get; init; } = 25;
    public int Seed { get; init; } = -1;
    public StableAudioSampler Sampler { get; init; } = StableAudioSampler.Euler;

    /// <summary>Real classifier-free guidance scale (`cfg_scale` in the reference). Default 6.0
    /// matches the real Gradio demo interface's own default (the `DiffusionTransformer` class-level
    /// API default is 1.0/no-CFG; 6.0 is what the shipped generation experience actually uses).
    /// Set to 1.0 to disable CFG entirely (skips the extra unconditioned forward pass).</summary>
    public float CfgScale { get; init; } = 6.0f;

    /// <summary>CFG guidance schedule: "flat" (default/constant) | "cosine" (smooth decay to 1.0) | "linear".</summary>
    public string GuidanceSchedule { get; init; } = "flat";

    /// <summary>CFG rescale factor (0.0 to 1.0, e.g. 0.7) to prevent latent explosion and clipping.</summary>
    public float Rescale { get; init; } = 0.0f;

    public required string OutputPath { get; init; }
    public Action<int, int>? Progress { get; init; }
}

public enum StableAudioSampler
{
    Euler,
    PingPong,
}

/// <summary>
/// End-to-end text-to-audio and music synthesis pipeline for Stable Audio 3.
///
/// <para><b>Status, 2026-09-02</b>: the text encoder (<see cref="T5GemmaEncoder"/>), DiT
/// (<see cref="StableAudioDiT"/>), and VAE (<see cref="AcousticVae"/>) are all real, weight-driven,
/// golden-verified-or-verified-in-progress ports -- see
/// docs/done/057-stable-audio-3-implementation-plan.md for the full status of each. All three share the
/// same <see cref="IWeightLoader"/> (the real checkpoint bundles DiT + VAE weights together).</para>
/// </summary>
public sealed class StableAudioPipeline : IDisposable
{
    private const int PromptMaxLength = 256;
    private const int CondTokenDim = 768;

    private readonly T5GemmaEncoder _textEncoder;
    private readonly StableAudioDiT _transformer;
    private readonly AcousticVae _vae;
    private readonly StableAudioParams _params;
    private readonly IWeightLoader _weights;
    private readonly GgufTokenizer? _tokenizer;
    private readonly IComputeBackend? _backend;
    private readonly bool _ownsBackend;
    private bool _disposed;

    public bool IsDisposed => _disposed;
    public StableAudioParams Params => _params;

    /// <param name="dit">Loader open on the real `stable-audio-open-1.0/model.safetensors`.</param>
    /// <param name="textEncoderWeights">Loader open on the real T5Gemma encoder checkpoint (e.g. the bundled `t5gemma-b-b-ul2/` subfolder).</param>
    /// <param name="textEncoderDir">Directory holding the real T5Gemma `tokenizer.json` (typically
    /// the same directory <paramref name="textEncoderWeights"/> was opened on). Required for
    /// <see cref="StableAudioRequest.Prompt"/> (raw-string) requests; omit if every caller supplies
    /// <see cref="StableAudioRequest.PromptTokenIds"/> directly instead.</param>
    /// <param name="params">Pipeline parameters.</param>
    /// <param name="backend">Optional compute backend. When null, auto-probes Vulkan GPU (falls back to CPU).</param>
    public StableAudioPipeline(IWeightLoader dit, IWeightLoader textEncoderWeights, string? textEncoderDir = null, StableAudioParams? @params = null, IComputeBackend? backend = null)
    {
        _params = @params ?? new StableAudioParams();
        _weights = dit;
        (_backend, _ownsBackend) = DiffusionBackendResolver.Resolve(backend);
        _transformer = StableAudioDiT.FromLoader(dit);
        _textEncoder = T5GemmaEncoder.FromLoader(textEncoderWeights);
        _vae = AcousticVae.FromLoader(dit);

        if (textEncoderDir is not null)
        {
            var tokSource = HuggingFaceTokenizerSource.Load(textEncoderDir);
            if (!tokSource.IsUsable || tokSource.Source is null)
                throw new InvalidOperationException(
                    $"Failed to load T5Gemma tokenizer from '{textEncoderDir}': {string.Join("; ", tokSource.Rejections)}");
            _tokenizer = GgufTokenizer.FromSource(tokSource.Source);
        }
    }

    /// <summary>
    /// Generates high-fidelity stereo audio from a text prompt (or pre-tokenized ids) and a
    /// duration specification.
    /// </summary>
    public float[] Generate(StableAudioRequest request)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);

        int[] promptTokenIds = ResolvePromptTokenIds(request);

        float duration = Math.Max(0.5f, request.DurationSeconds);
        int effectiveSeqLen = StableAudioScheduleKernels.EffectiveSeqLen(duration, _params.LatentFrameRate);
        int seqLen = StableAudioScheduleKernels.PaddedSeqLen(effectiveSeqLen, _params.LatentFrameRate);
        int totalLatentElements = seqLen * _params.LatentChannels;

        var rng = request.Seed >= 0 ? new Random(request.Seed) : new Random();
        var latent = SampleGaussian(totalLatentElements, rng);
        StableAudioDebugHooks.MaybeLoadNoise(latent);

        float[] pcm = GenerateFromLatent(
            latent, seqLen, promptTokenIds, duration,
            Math.Max(1, request.Steps), request.CfgScale, request.Progress, effectiveSeqLen,
            request.GuidanceSchedule, request.Rescale, request.Sampler, rng);

        // Real `generate_diffusion_cond` trims the padded-headroom decode back to the requested
        // duration's real sample count before returning/writing.
        int requestedSamples = (int)MathF.Round(duration * _params.SampleRate) * _params.AudioChannels;
        if (requestedSamples > 0 && requestedSamples < pcm.Length) pcm = pcm[..requestedSamples];

        if (!string.IsNullOrEmpty(request.OutputPath))
        {
            var dir = Path.GetDirectoryName(request.OutputPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }

            WavWriter.WriteWav(request.OutputPath, pcm, _params.SampleRate, _params.AudioChannels, DitherMode.Tpdf);
        }

        return pcm;
    }

    /// <summary>
    /// Real generation core (conditioning assembly + Euler/CFG loop + VAE decode) from an explicit
    /// starting latent, factored out of <see cref="Generate"/> so a golden test can drive it with a
    /// fixed (not randomly-sampled) latent and compare the full real pipeline's output directly
    /// against a real end-to-end Python reference run -- <see cref="Generate"/> is just this plus
    /// real Gaussian noise sampling and the WAV-file side effect. <c>internal</c>, not private, for
    /// exactly that test (see <c>StableAudioPipelineGoldenParityTests</c>).
    /// </summary>
    internal float[] GenerateFromLatent(
        float[] initialLatent, int seqLen, int[] promptTokenIds, float durationSeconds,
        int steps, float cfgScale, Action<int, int>? progress = null, int? effectiveSeqLen = null,
        string guidanceSchedule = "flat", float rescale = 0.0f,
        StableAudioSampler sampler = StableAudioSampler.Euler, Random? stepNoiseRng = null)
    {
        if (sampler is not (StableAudioSampler.Euler or StableAudioSampler.PingPong))
            throw new ArgumentOutOfRangeException(nameof(sampler));
        if (sampler == StableAudioSampler.PingPong && _backend is IVisionOpsBackend && _backend is IImageOpsBackend)
            throw new NotSupportedException("Stable Audio ping-pong currently requires the CPU backend.");
        if (sampler == StableAudioSampler.PingPong && stepNoiseRng is null)
            throw new ArgumentNullException(nameof(stepNoiseRng));
        var (condTokens, secondsTotalRaw) = BuildConditioning(promptTokenIds, durationSeconds);
        int nCond = condTokens.Length / CondTokenDim;
        var nullCondTokens = new float[condTokens.Length]; // real `null_embed = torch.zeros_like(...)`
        int validTokens = effectiveSeqLen is int effLen
            ? StableAudioScheduleKernels.ValidLatentTokens(effLen, seqLen, _params.LatentFrameRate)
            : seqLen;

        if (_backend is IVisionOpsBackend visionOps && _backend is IImageOpsBackend imageOps)
        {
            var gpuWeights = _transformer.EnsureGpuWeights(_backend);
            using var ws = new StableAudio3GpuWorkspace(_backend, maxSeqLen: Math.Max(seqLen, 16), memoryTokens: 64, dim: 1024, ioChannels: 256, ffInner: 4096, nCondMax: Math.Max(nCond, 32));

            // Upload initial latent once into ws.Latent
            using (var hostLatent = _backend.Upload(initialLatent, ws.Latent.Shape, exact: true))
            {
                _backend.AddInPlace(ws.Latent, hostLatent);
            }

            _transformer.PrepareLocalAdds(ws);

            // Precompute cross-attention conditioning ONCE for both conditional and unconditional passes
            _transformer.PrecomputeConditioningGpu(condTokens, nCond, isCond: true, ws, gpuWeights, _backend);
            _transformer.PrecomputeConditioningGpu(nullCondTokens, nCond, isCond: false, ws, gpuWeights, _backend);

            int totalLatentElements = initialLatent.Length;
            var condHost = new float[totalLatentElements];
            var uncondHost = new float[totalLatentElements];
            var condDenoised = new float[totalLatentElements];
            var uncondDenoised = new float[totalLatentElements];
            var diff = new float[totalLatentElements];
            var velocity = new float[totalLatentElements];
            var latentHost = (float[])initialLatent.Clone();

            for (int step = 0; step < steps; step++)
            {
                float t = 1.0f - (float)step / steps;
                float nextT = 1.0f - (float)(step + 1) / steps;
                if (effectiveSeqLen is int eff)
                {
                    t = StableAudioScheduleKernels.ShiftTimestep(t, eff);
                    nextT = StableAudioScheduleKernels.ShiftTimestep(nextT, eff);
                }
                float dt = nextT - t;

                imageOps.BeginBatch();
                _transformer.ForwardGpuCore(ws, seqLen, secondsTotalRaw, t, isCond: true, nCond, gpuWeights, visionOps, imageOps, ws.CondOutput);
                if (cfgScale != 1.0f)
                {
                    _transformer.ForwardGpuCore(ws, seqLen, secondsTotalRaw, t, isCond: false, nCond, gpuWeights, visionOps, imageOps, ws.UncondOutput);
                }
                imageOps.EndBatch();

                if (cfgScale == 1.0f)
                {
                    imageOps.BeginBatch();
                    visionOps.FluxEulerStep(ws.Latent, ws.CondOutput, dt, totalLatentElements);
                    imageOps.EndBatch();
                }
                else
                {
                    imageOps.Download(ws.CondOutput, condHost);
                    imageOps.Download(ws.UncondOutput, uncondHost);

                    for (int i = 0; i < totalLatentElements; i++)
                    {
                        condDenoised[i] = latentHost[i] - condHost[i] * t;
                        uncondDenoised[i] = latentHost[i] - uncondHost[i] * t;
                        diff[i] = condDenoised[i] - uncondDenoised[i];
                    }

                    float stepCfg = guidanceSchedule.ToLowerInvariant() switch
                    {
                        "cosine" => 1.0f + (cfgScale - 1.0f) * MathF.Sin(Math.Clamp(t, 0f, 1f) * MathF.PI * 0.5f),
                        "linear" => 1.0f + (cfgScale - 1.0f) * Math.Clamp(t, 0f, 1f),
                        _ => cfgScale
                    };

                    float[]? origCond = rescale > 0f ? (float[])condDenoised.Clone() : null;

                    StableAudioScheduleKernels.ApplyApg(
                        condDenoised, diff, stepCfg, 1.0f, validTokens, seqLen, _params.LatentChannels, condDenoised);

                    if (origCond is not null)
                    {
                        double condNorm = 0, guidedNorm = 0;
                        int validCount = validTokens * _params.LatentChannels;
                        for (int i = 0; i < validCount; i++)
                        {
                            condNorm += (double)origCond[i] * origCond[i];
                            guidedNorm += (double)condDenoised[i] * condDenoised[i];
                        }
                        if (guidedNorm > 1e-12)
                        {
                            float factor = (float)(Math.Sqrt(condNorm) / Math.Sqrt(guidedNorm));
                            float scale = rescale * factor + (1.0f - rescale);
                            for (int i = 0; i < validCount; i++) condDenoised[i] *= scale;
                        }
                    }

                    for (int i = 0; i < totalLatentElements; i++)
                    {
                        velocity[i] = (latentHost[i] - condDenoised[i]) / t;
                        latentHost[i] += dt * velocity[i];
                    }

                    using var velGpu = _backend.Upload(velocity, ws.CondOutput.Shape, exact: true);
                    imageOps.BeginBatch();
                    visionOps.FluxEulerStep(ws.Latent, velGpu, dt, totalLatentElements);
                    imageOps.EndBatch();
                }

                progress?.Invoke(step + 1, steps);
            }

            // Exactly ONE readback of the latent after all steps finish
            imageOps.Download(ws.Latent, latentHost);
            StableAudioDebugHooks.Dump("final", latentHost);
            return _vae.Decode(latentHost, seqLen);
        }

        _transformer.ValidLatentTokens = effectiveSeqLen is not null ? validTokens : null;
        var latent = initialLatent;
        StableAudioDebugHooks.Dump("noise", latent);
        StableAudioDebugHooks.Dump("cross", condTokens);
        for (int step = 0; step < steps; step++)
        {
            float t = 1.0f - (float)step / steps;
            float nextT = 1.0f - (float)(step + 1) / steps;
            if (effectiveSeqLen is int eff)
            {
                t = StableAudioScheduleKernels.ShiftTimestep(t, eff);
                nextT = StableAudioScheduleKernels.ShiftTimestep(nextT, eff);
            }
            float dt = nextT - t;

            float stepCfg = guidanceSchedule.ToLowerInvariant() switch
            {
                "cosine" => 1.0f + (cfgScale - 1.0f) * MathF.Sin(Math.Clamp(t, 0f, 1f) * MathF.PI * 0.5f),
                "linear" => 1.0f + (cfgScale - 1.0f) * Math.Clamp(t, 0f, 1f),
                _ => cfgScale
            };

            var v = PredictVelocity(latent, seqLen, condTokens, nullCondTokens, nCond, secondsTotalRaw, t, stepCfg, validTokens, rescale);
            if (step == 0) StableAudioDebugHooks.Dump("out0", v);

            if (sampler == StableAudioSampler.PingPong)
            {
                var noise = SampleGaussian(latent.Length, stepNoiseRng!);
                StableAudioScheduleKernels.ApplyPingPong(latent, v, noise, t, nextT);
            }
            else
            {
                for (int i = 0; i < latent.Length; i++)
                    latent[i] += dt * v[i];
            }

            progress?.Invoke(step + 1, steps);
        }

        StableAudioDebugHooks.Dump("final", latent);
        return _vae.Decode(latent, seqLen);
    }

    private int[] ResolvePromptTokenIds(StableAudioRequest request)
    {
        bool hasPrompt = !string.IsNullOrEmpty(request.Prompt);
        bool hasIds = request.PromptTokenIds is not null;
        if (hasPrompt == hasIds)
            throw new ArgumentException("Exactly one of StableAudioRequest.Prompt or PromptTokenIds must be set.");

        if (hasIds) return request.PromptTokenIds!;

        if (_tokenizer is null)
            throw new InvalidOperationException(
                "StableAudioRequest.Prompt requires the pipeline to be constructed with a textEncoderDir (real T5Gemma tokenizer.json).");

        return [.. _tokenizer.Encode(request.Prompt!)];
    }

    /// <summary>
    /// Real classifier-free guidance, matching `DiffusionTransformer.forward`'s CFG branch exactly
    /// (rectified-flow objective, real default `apg_scale=1.0` -- full Adaptive Projected Guidance,
    /// not vanilla CFG; the real Gradio demo interface's own default, not just the class's raw API
    /// default of no-CFG): runs the DiT twice (conditioned + unconditioned, the latter with an
    /// all-zero cross-attn context, `global_embed`/`seconds_total` conditioning shared unchanged
    /// between both passes), converts both outputs to denoised-`x` estimates, projects their
    /// difference to keep only the component ORTHOGONAL to the conditioned estimate (`apg_project`
    /// in the reference -- a single global dot product/norm over the whole `[seqLen,256]` latent,
    /// not per-channel), then re-derives the guided velocity from the guided denoised estimate.
    /// </summary>
    private float[] PredictVelocity(
        float[] latent, int seqLen,
        float[] condTokens, float[] nullCondTokens, int nCond,
        float[] secondsTotalRaw, float sigma, float cfgScale,
        int validTokens, float rescale = 0.0f)
    {
        var condOutput = _transformer.Forward(latent, seqLen, condTokens, nCond, secondsTotalRaw, timestep: sigma);
        if (cfgScale == 1.0f) return condOutput;

        var uncondOutput = _transformer.Forward(latent, seqLen, nullCondTokens, nCond, secondsTotalRaw, timestep: sigma);

        int n = latent.Length;
        var condDenoised = new float[n];
        var diff = new float[n];
        for (int i = 0; i < n; i++)
        {
            condDenoised[i] = latent[i] - condOutput[i] * sigma;
            float uncondDenoised = latent[i] - uncondOutput[i] * sigma;
            diff[i] = condDenoised[i] - uncondDenoised;
        }

        var cfgDenoised = new float[n];
        StableAudioScheduleKernels.ApplyApg(
            condDenoised, diff, cfgScale, 1.0f, validTokens, seqLen, _params.LatentChannels, cfgDenoised);

        if (rescale > 0.0f)
        {
            double condNorm = 0, guidedNorm = 0;
            int validCount = validTokens * _params.LatentChannels;
            for (int i = 0; i < validCount; i++)
            {
                condNorm += (double)condDenoised[i] * condDenoised[i];
                guidedNorm += (double)cfgDenoised[i] * cfgDenoised[i];
            }
            if (guidedNorm > 1e-12)
            {
                float factor = (float)(Math.Sqrt(condNorm) / Math.Sqrt(guidedNorm));
                float scale = rescale * factor + (1.0f - rescale);
                for (int i = 0; i < validCount; i++) cfgDenoised[i] *= scale;
            }
        }

        var velocity = new float[n];
        for (int i = 0; i < n; i++)
        {
            velocity[i] = (latent[i] - cfgDenoised[i]) / sigma;
        }
        return velocity;
    }

    /// <summary>
    /// Real cross-attention conditioning assembly, matching `diffusion.py`'s
    /// `get_conditioning_inputs`: `cross_attn_cond = concat([prompt(256,768), seconds_total(1,768)])`,
    /// with the real T5GemmaConditioner's `padding_mode="learned"` substitution applied to padded
    /// prompt rows, and `seconds_total`'s own raw embedding returned separately for the DiT's
    /// global (AdaLN) conditioning input.
    /// </summary>
    private (float[] condTokens, float[] secondsTotalRaw) BuildConditioning(int[] promptTokenIds, float durationSeconds)
    {
        int realLen = Math.Min(promptTokenIds.Length, PromptMaxLength);
        var paddedIds = new int[PromptMaxLength];
        var mask = new bool[PromptMaxLength];
        for (int i = 0; i < PromptMaxLength; i++)
        {
            if (i < realLen)
            {
                paddedIds[i] = promptTokenIds[i];
                mask[i] = true;
            }
        }

        var promptEmbed = _textEncoder.Encode(paddedIds, mask);

        var paddingEmbedding = _weights.ReadF32("conditioner.conditioners.prompt.padding_embedding");
        for (int t = 0; t < PromptMaxLength; t++)
        {
            if (!mask[t]) paddingEmbedding.AsSpan().CopyTo(promptEmbed.AsSpan(t * CondTokenDim, CondTokenDim));
        }

        var secondsTotalRaw = SecondsTotalEmbedding(durationSeconds);

        var condTokens = new float[(PromptMaxLength + 1) * CondTokenDim];
        promptEmbed.AsSpan().CopyTo(condTokens);
        secondsTotalRaw.AsSpan().CopyTo(condTokens.AsSpan(PromptMaxLength * CondTokenDim, CondTokenDim));

        return (condTokens, secondsTotalRaw);
    }

    /// <summary>
    /// Real `NumberConditioner`/`NumberEmbedder` for `seconds_total`: normalize to [0,1] over
    /// `[min_val,max_val]=[0,384]`, `ExpoFourierFeatures(256, 0.5, 10000.0)`, then the real
    /// `conditioner.conditioners.seconds_total.embedder.embedding.1` linear (256→768, WITH bias).
    /// </summary>
    private float[] SecondsTotalEmbedding(float durationSeconds)
    {
        float normalized = Math.Clamp(durationSeconds, 0f, 384f) / 384f;

        const int fDim = 256;
        int half = fDim / 2;
        var feats = new float[fDim];
        float logMin = MathF.Log(0.5f);
        float logMax = MathF.Log(10000f);
        for (int i = 0; i < half; i++)
        {
            float ramp = half == 1 ? 0f : (float)i / (half - 1);
            float freq = MathF.Exp(ramp * (logMax - logMin) + logMin);
            float arg = normalized * freq * 2f * MathF.PI;
            feats[i] = MathF.Cos(arg);
            feats[half + i] = MathF.Sin(arg);
        }

        var w = _weights.ReadF32("conditioner.conditioners.seconds_total.embedder.embedding.1.weight");
        var b = _weights.ReadF32("conditioner.conditioners.seconds_total.embedder.embedding.1.bias");
        return DiffusionOps.Linear(feats, w, b, 1, fDim, CondTokenDim);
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
        if (_ownsBackend && _backend is IDisposable d)
        {
            d.Dispose();
        }
    }
}
