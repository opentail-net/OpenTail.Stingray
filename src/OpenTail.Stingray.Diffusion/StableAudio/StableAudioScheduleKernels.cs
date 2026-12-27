namespace OpenTail.Stingray.Diffusion.StableAudio;

/// <summary>
/// Real `stable_audio_tools.inference.generation.generate_diffusion_cond` duration-padding and
/// `stable_audio_tools.inference.sampling.DistributionShift` timestep-warp formulas, confirmed from
/// GitHub `main` source (fetched fresh this session -- these functions do not exist in the PyPI
/// 0.0.19 release's `sampling.py`, which has no `DistributionShift`/`dist_shift` concept at all) and
/// from the real `model_config.json` for all three shipped checkpoints (Small Music, Small SFX,
/// Medium), which all set `use_effective_length_for_schedule: true`, `mask_padding_attention: true`,
/// `distribution_shift_options: {"type": "full", "min_length": 256, "max_length": 4096}` (Small)/
/// `{"min_length": 256, "max_length": 4096}` (Medium, `type` omitted -- real code defaults to "full").
///
/// <para>Shared between <see cref="StableAudioPipeline"/> (Small) and
/// <see cref="StableAudioMediumPipeline"/> (Medium) since the real formula and config values are
/// byte-identical between all three checkpoints (CLAUDE.md rule 7).</para>
///
/// <para><b>Known, documented gap</b>: the real reference also masks self-/cross-attention over the
/// padding region (`mask_padding_attention: true`) so the DiT never attends INTO the padded tail.
/// Neither <c>StableAudioDiT</c> nor <c>StableAudioMediumDiT</c> currently accepts an attention mask
/// at all (both run full, unmasked attention over the whole latent) -- wiring that through is a
/// larger structural change than this pass covers, so it is NOT implemented here. The padding
/// itself, the schedule shift, and the final trim ARE implemented; the model still "sees" the
/// padded tail unmasked during generation, which is a real, acknowledged divergence from the
/// reference until attention masking is added.</para>
/// </summary>
public static class StableAudioScheduleKernels
{
    /// <summary>Advance a rectified-flow latent with the post-trained ping-pong sampler.
    /// The caller supplies fresh standard-normal noise for each step.</summary>
    public static void ApplyPingPong(Span<float> latent, ReadOnlySpan<float> velocity,
        ReadOnlySpan<float> noise, float sigma, float nextSigma)
    {
        if (velocity.Length != latent.Length || noise.Length != latent.Length)
            throw new ArgumentException("Latent, velocity and noise lengths must match.");
        if (!float.IsFinite(sigma) || !float.IsFinite(nextSigma) || sigma < 0f || sigma > 1f || nextSigma < 0f || nextSigma > sigma)
            throw new ArgumentOutOfRangeException(nameof(nextSigma));
        for (int i = 0; i < latent.Length; i++)
        {
            float denoised = latent[i] - sigma * velocity[i];
            latent[i] = (1f - nextSigma) * denoised + nextSigma * noise[i];
        }
    }

    private const float DurationPaddingSeconds = 6.0f; // real `duration_padding_sec` default
    private const int MinLatentLength = 256;  // real `distribution_shift_options.min_length`
    private const int MaxLatentLength = 4096; // real `distribution_shift_options.max_length`
    private const float BaseShift = 0.5f;     // real `DistributionShift.base_shift` default
    private const float MaxShift = 1.15f;     // real `DistributionShift.max_shift` default

    /// <summary>Real effective (unpadded) latent frame count for <paramref name="durationSeconds"/>.</summary>
    public static int EffectiveSeqLen(float durationSeconds, float latentFrameRate) =>
        (int)Math.Ceiling(durationSeconds * latentFrameRate);

    /// <summary>
    /// Real `adapt_duration_to_conditioning` padding: generate at
    /// `requestedSeconds + duration_padding_sec` frames (capped at <see cref="MaxLatentLength"/>,
    /// which doubles as this port's practical max-length cap since the real per-checkpoint
    /// `sample_size` isn't independently available here). Never shorter than the effective length.
    /// </summary>
    /// <summary>
    /// Latent tokens the DiT treats as real (the rest have V zeroed in self-attention and are excluded from the
    /// APG norm): <c>effective + floor(duration_padding_sec * latent_rate)</c>, capped at <paramref name="seqLen"/>
    /// -- audio.cpp stable_audio sampler.cpp make_padding_mask. The padded length rounds the headroom UP, so this is
    /// usually one token shorter (found 2026-09-27 against the reference's dumped padding mask).
    /// </summary>
    public static int ValidLatentTokens(int effectiveSeqLen, int seqLen, float latentFrameRate) =>
        Math.Min(seqLen, effectiveSeqLen + (int)MathF.Floor(DurationPaddingSeconds * latentFrameRate));

    public static int PaddedSeqLen(int effectiveSeqLen, float latentFrameRate)
    {
        int padded = effectiveSeqLen + (int)MathF.Ceiling(DurationPaddingSeconds * latentFrameRate);
        return Math.Clamp(padded, effectiveSeqLen, MaxLatentLength);
    }

    /// <summary>
    /// Real classifier-free guidance with Adaptive Projected Guidance (APG), matching audio.cpp
    /// <c>rf_dit.cpp</c> <c>build_cfg_model_output</c> and Python <c>stable-audio-tools</c> APG.
    /// Operates in x0 space: <paramref name="condX0"/> and <paramref name="diff"/> (cond_x0 - uncond_x0).
    /// <para>Padded tokens (indices &gt;= <paramref name="validTokens"/>) are masked out of the global
    /// norm and dot product, and their orthogonal component is masked to 0. When <paramref name="apgScale"/>
    /// is 1.0 (default), padded tokens receive zero CFG guidance (<c>out = condX0</c>).</para>
    /// </summary>
    public static void ApplyApg(
        ReadOnlySpan<float> condX0,
        ReadOnlySpan<float> diff,
        float cfgScale,
        float apgScale,
        int validTokens,
        int totalTokens,
        int channels,
        Span<float> outDenoisedX0)
    {
        int validCount = Math.Clamp(validTokens, 0, totalTokens) * channels;
        int totalCount = totalTokens * channels;

        if (condX0.Length < totalCount || diff.Length < totalCount || outDenoisedX0.Length < totalCount)
            throw new ArgumentException("Input/output spans must have at least totalTokens * channels elements.");

        // Global norm over valid tokens only. Reference: sqrt(norm_sq + 1e-16).
        double normSq = 0;
        for (int i = 0; i < validCount; i++)
        {
            normSq += (double)condX0[i] * condX0[i];
        }

        float invNorm = (float)(1.0 / Math.Sqrt(normSq + 1e-16));

        // Global dot product over valid tokens only.
        double dot = 0;
        for (int i = 0; i < validCount; i++)
        {
            dot += (double)diff[i] * ((double)condX0[i] * invNorm);
        }

        // Valid tokens: orthogonal guidance applied
        for (int i = 0; i < validCount; i++)
        {
            float v1Normalized = condX0[i] * invNorm;
            float parallel = (float)dot * v1Normalized;
            float orthogonal = diff[i] - parallel;
            float cfgDiff = apgScale * orthogonal + (1.0f - apgScale) * diff[i];
            outDenoisedX0[i] = condX0[i] + (cfgScale - 1.0f) * cfgDiff;
        }

        // Padded tokens: orthogonal is masked by 0
        for (int i = validCount; i < totalCount; i++)
        {
            float cfgDiff = (1.0f - apgScale) * diff[i];
            outDenoisedX0[i] = condX0[i] + (cfgScale - 1.0f) * cfgDiff;
        }
    }

    // Real SAMPLING schedule default (`DiffusionModel.sampling_dist_shift` when the config has no
    // `sampling_distribution_shift_options`, true for all three shipped base checkpoints):
    // `LogSNRShift(rate=0, anchor_logsnr=-6.2, logsnr_end=2.0)`, anchor_length default 2000.
    private const float LogSnrAnchor = -6.2f;
    private const float LogSnrEnd = 2.0f;
    private const float LogSnrRate = 0f;
    private const float LogSnrAnchorLength = 2000f;

    /// <summary>
    /// The real inference-time timestep warp: `LogSNRShift.shift` with the model's sampling defaults
    /// (`models/diffusion.py`: `sampling_dist_shift = LogSNRShift(rate=0, anchor_logsnr=-6.2,
    /// logsnr_end=2.0)`; the vendored C++ reference's `shifted_logsnr_timestep` is the same):
    /// <c>logsnr = end - t·(end - start)</c>, <c>t_out = sigmoid(-logsnr)</c>, endpoints 0 and 1 kept
    /// exact. With rate 0 the schedule doesn't depend on length; the parameter stays for configs with
    /// rate &gt; 0.
    ///
    /// <para><b>Fixed 2026-09-25</b>: this used to apply `DistributionShift` from
    /// `distribution_shift_options`, which is the TRAINING timestep distribution, not the sampling
    /// schedule. That warped every step toward the wrong noise levels and was why our generations
    /// came out muffled (7-20× less high-frequency energy than the reference) and insensitive to
    /// CFG.</para>
    /// </summary>
    public static float ShiftTimestep(float t, int effectiveSeqLen)
    {
        if (t <= 0f) return 0f;
        if (t >= 1f) return 1f;
        float logSnrStart = LogSnrAnchor - LogSnrRate * MathF.Log2(Math.Max(1, effectiveSeqLen) / LogSnrAnchorLength);
        float logSnr = LogSnrEnd - t * (LogSnrEnd - logSnrStart);
        return 1f / (1f + MathF.Exp(logSnr));
    }

    /// <summary>The TRAINING timestep distribution warp (`DistributionShift`, from the checkpoint's
    /// `distribution_shift_options`). Not used for sampling; kept for reference and tests.</summary>
    public static float TrainingDistributionShift(float t, int effectiveSeqLen)
    {
        int clamped = Math.Clamp(effectiveSeqLen, MinLatentLength, MaxLatentLength);
        float mu = -(BaseShift + (MaxShift - BaseShift) * (clamped - MinLatentLength) / (MaxLatentLength - MinLatentLength));
        float expMu = MathF.Exp(mu);
        float oneMinusT = Math.Max(1e-7f, 1f - t);
        float ratioTerm = 1f / oneMinusT - 1f;
        return 1f - expMu / (expMu + ratioTerm);
    }
}
