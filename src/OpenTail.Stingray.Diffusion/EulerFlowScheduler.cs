namespace OpenTail.Stingray.Diffusion;

/// <summary>Which direction a step from one noise level to the next takes.</summary>
public enum FlowSteps
{
    /// <summary>The one at its start.</summary>
    Euler,

    /// <summary>The one half way, in the logarithm of the level: two forward passes for each step but the last. k-diffusion's dpm_2.</summary>
    Midpoint,

    /// <summary>The mean of the ones at both ends: two forward passes for each step but the last. k-diffusion's heun.</summary>
    Heun,

    /// <summary>The mean of a curve through this and the last two; the first step takes the one half way. Adams-Bashforth of third order, ComfyUI's ab3.</summary>
    Adams,
}

/// <summary>
/// Euler flow-matching scheduler for FLUX.1 and similar rectified flow models.
///
/// Flow matching defines a straight-line path from noise (t=1) to data (t=0):
///   x(t) = (1-t)*x_data + t*x_noise
/// The velocity field v(x,t) ≈ x_data - x_noise points from noise toward data.
///
/// Euler step:  x_{t-dt} = x_t - dt * v_predicted
/// (dt > 0; equivalently, since our scheduler uses dt = tNext-t &lt; 0: x -= dt*v)
///
/// FLUX.1-schnell default: 4 steps, linear schedule from t=1 → t=0.
/// FLUX.1-dev:             28 steps with optional time-shifting.
/// </summary>
public sealed class EulerFlowScheduler
{
    private readonly float[] _timesteps;

    public int NumSteps => _timesteps.Length;
    public ReadOnlySpan<float> Timesteps => _timesteps;

    private EulerFlowScheduler(float[] timesteps) => _timesteps = timesteps;

    /// <summary>
    /// Create a scheduler with linearly spaced timesteps.
    /// </summary>
    /// <param name="numSteps">Number of denoising steps.</param>
    /// <param name="shift">
    /// Time-shift parameter (FLUX.1-dev uses shift≈3 for high resolution;
    /// schnell uses shift=1 = no shift).
    /// </param>
    public static EulerFlowScheduler Linear(int numSteps, float shift = 1f)
    {
        var ts = new float[numSteps];
        for (int i = 0; i < numSteps; i++)
        {
            // Linear from 1 → 0, evaluated at the start of each interval
            float t = 1f - (float)i / numSteps;
            // Apply optional sigma-shift: t' = t / (t + (1-t)/shift)
            if (shift != 1f)
                t = t * shift / (1f + (shift - 1f) * t);
            ts[i] = t;
        }
        return new EulerFlowScheduler(ts);
    }

    /// <summary>Create a scheduler from a model's own noise levels.</summary>
    /// <param name="levels">The level each step starts from, then the 0 that the last step ends at.</param>
    public static EulerFlowScheduler FromLevels(ReadOnlySpan<float> levels)
    {
        if (levels.Length < 2 || levels[^1] != 0f) throw new ArgumentException("The noise levels need at least one step and a 0 at the end.", nameof(levels));
        return new EulerFlowScheduler(levels[..^1].ToArray());
    }

    /// <summary>
    /// The "beta" schedule: levels close together at both ends and far apart in the middle, as a beta distribution's quantiles are. ComfyUI's <c>beta_scheduler</c> over a
    /// model with 1000 unshifted levels: rounded to thousandths, and one that comes twice is left out, so many steps may become fewer.
    /// </summary>
    public static EulerFlowScheduler Beta(int numSteps, double alpha = 0.6, double beta = 0.6)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(numSteps, 1);
        var levels = new List<float>(numSteps);
        for (int i = 0; i < numSteps; i++)
        {
            float level = (float)((Math.Round(BetaDistribution.Quantile(1.0 - (double)i / numSteps, alpha, beta) * 999) + 1) / 1000);
            if (levels.Count == 0 || level != levels[^1]) levels.Add(level);
        }
        return new EulerFlowScheduler([.. levels]);
    }

    /// <summary>
    /// Run the full denoising loop.
    /// </summary>
    /// <param name="noise">Initial noise tensor (will be modified in-place).</param>
    /// <param name="ditForward">
    /// Function (latent, timestep) → velocity prediction.
    /// Receives the current noisy latent and scalar t ∈ [0,1].
    /// </param>
    /// <param name="progress">Optional progress callback (step, totalSteps).</param>
    /// <param name="steps">Which direction each step takes.</param>
    public float[] Denoise(float[] noise,
                           Func<float[], float, float[]> ditForward,
                           Action<int, int>? progress = null,
                           int sign = -1,
                           FlowSteps steps = FlowSteps.Euler)
    {
        // Telemetry wrapper: with no listener this is one extra call and a flag check. Step boundaries come from the
        // progress callback (invoked once at the end of every step), so the loop below is unchanged.
        if (!DiffusionTelemetry.Enabled)
            return DenoiseCore(noise, ditForward, progress, sign, steps);

        const string Scheduler = "euler_flow";
        long loopStart = System.Diagnostics.Stopwatch.GetTimestamp();
        long stepStart = loopStart;
        int stepsRun = 0;
        bool completed = false;
        void OnStep(int step, int total)
        {
            DiffusionTelemetry.RecordStep(Scheduler, stepStart);
            stepsRun = step;
            stepStart = System.Diagnostics.Stopwatch.GetTimestamp();
            progress?.Invoke(step, total);
        }
        try
        {
            var result = DenoiseCore(noise, ditForward, OnStep, sign, steps);
            completed = true;
            return result;
        }
        finally
        {
            DiffusionTelemetry.RecordLoop(Scheduler, stepsRun, loopStart, completed);
        }
    }

    private float[] DenoiseCore(float[] noise,
                                Func<float[], float, float[]> ditForward,
                                Action<int, int>? progress,
                                int sign,
                                FlowSteps steps)
    {
        var x = (float[])noise.Clone();
        int n = _timesteps.Length;
        List<(float Level, float[] Direction)> before = [];   // the newest first

        for (int i = 0; i < n; i++)
        {
            float t     = _timesteps[i];
            float tNext = (i + 1 < n) ? _timesteps[i + 1] : 0f;
            float dt    = t - tNext;  // positive step size (we integrate backward from t=1 → t=0)

            // Predict velocity
            var v = ditForward(x, t);
            if (steps == FlowSteps.Midpoint && tNext > 0f || steps == FlowSteps.Adams && i == 0)
            {
                float half = steps == FlowSteps.Midpoint ? MathF.Sqrt(t * tNext) : (t + tNext) / 2;
                var there = new float[x.Length];
                for (int j = 0; j < x.Length; j++) there[j] = x[j] + sign * (t - half) * v[j];
                if (steps == FlowSteps.Adams) before.Add((t, v));
                v = ditForward(there, half);
            }
            else if (steps == FlowSteps.Heun && tNext > 0f)
            {
                var there = new float[x.Length];
                for (int j = 0; j < x.Length; j++) there[j] = x[j] + sign * dt * v[j];
                var end = ditForward(there, tNext);
                for (int j = 0; j < x.Length; j++) there[j] = (v[j] + end[j]) / 2;
                v = there;
            }
            else if (steps == FlowSteps.Adams)
            {
                before.Insert(0, (t, v));
                if (before.Count > 3) before.RemoveAt(3);
                v = MeanDirection(before, t, tNext);
            }

            // Euler step (flow matching, backward integration):
            //   x_{t - Δt} = x_t - Δt * v   (Δt = t - tNext > 0), i.e. sign=-1 (default).
            // `sign` exists (2026-09-12) because this scheduler is shared across architecturally
            // independent DiTs whose ported forward passes don't necessarily agree on which
            // direction "velocity" points: commit 0c52407 fixed this exact integration direction
            // for FLUX.1 (verified against real diffusers sampling.py), but that flip silently
            // changed behavior for every OTHER caller too -- Z-Image's S3-DiT turned out to need
            // the OPPOSITE sign (confirmed empirically: pre-VAE latent std dropped from a diverging
            // ~2.2 to a healthy ~1.3, and output changed from pure noise to a correct, coherent
            // image -- see ZImagePipeline.cs's call site and docs/00-current-work.md's 2026-09-12
            // entry). Do not assume every future caller can safely omit this parameter -- verify
            // against a real reference image, the same way both existing callers were.
            for (int j = 0; j < x.Length; j++)
                x[j] += sign * dt * v[j];

            progress?.Invoke(i + 1, n);
        }
        return x;
    }

    /// <summary>The mean, over the step, of the curve through the directions found so far.</summary>
    private static float[] MeanDirection(List<(float Level, float[] Direction)> found, float from, float to)
    {
        var mean = new float[found[0].Direction.Length];
        for (int j = 0; j < found.Count; j++)
        {
            // How much this direction weighs along the step. Two points give the mean of a curve of this degree exactly.
            double weight = 0;
            foreach (double at in new[] { 0.5 - 0.5 / Math.Sqrt(3), 0.5 + 0.5 / Math.Sqrt(3) })
            {
                double level = from + at * (to - from), share = 0.5;
                for (int k = 0; k < found.Count; k++)
                    if (k != j) share *= (level - found[k].Level) / (found[j].Level - (double)found[k].Level);
                weight += share;
            }
            System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(found[j].Direction, (float)weight, mean, mean);
        }
        return mean;
    }

    /// <summary>
    /// Pack image latent [1, C, H, W] into sequence of patches [nPatches, patchDim].
    /// FLUX uses 2×2 patches over the latent spatial dims.
    /// patchDim = patchSize * patchSize * latentChannels = 2*2*16 = 64.
    /// Ordering: channel-first (ch, ky, kx) — matches FLUX patchify convention.
    /// </summary>
    public static float[] PackLatent(float[] latent, int c, int h, int w, int patchSize = 2)
    {
        int pH = h / patchSize, pW = w / patchSize;
        int patchDim = patchSize * patchSize * c;
        int nPatches = pH * pW;
        var packed = new float[nPatches * patchDim];

        for (int ph = 0; ph < pH; ph++)
        {
            for (int pw = 0; pw < pW; pw++)
            {
                int patchIdx = ph * pW + pw;
                int packOff  = patchIdx * patchDim;
                int flatIdx  = 0;
                for (int ch = 0; ch < c; ch++)
                {
                    for (int ky = 0; ky < patchSize; ky++)
                    {
                        for (int kx = 0; kx < patchSize; kx++)
                        {
                            int ih = ph * patchSize + ky;
                            int iw = pw * patchSize + kx;
                            packed[packOff + flatIdx++] = latent[ch * h * w + ih * w + iw];
                        }
                    }
                }
            }
        }
        return packed;
    }

    /// <summary>
    /// Unpack sequence [nPatches, patchDim] back to latent [C, H, W].
    /// </summary>
    public static float[] UnpackLatent(float[] packed, int c, int h, int w, int patchSize = 2)
    {
        int pH = h / patchSize, pW = w / patchSize;
        int patchDim = patchSize * patchSize * c;
        var latent = new float[c * h * w];

        for (int ph = 0; ph < pH; ph++)
        {
            for (int pw = 0; pw < pW; pw++)
            {
                int patchIdx = ph * pW + pw;
                int packOff  = patchIdx * patchDim;
                int flatIdx  = 0;
                for (int ch = 0; ch < c; ch++)
                {
                    for (int ky = 0; ky < patchSize; ky++)
                    {
                        for (int kx = 0; kx < patchSize; kx++)
                        {
                            int ih = ph * patchSize + ky;
                            int iw = pw * patchSize + kx;
                            latent[ch * h * w + ih * w + iw] = packed[packOff + flatIdx++];
                        }
                    }
                }
            }
        }
        return latent;
    }

    /// <summary>
    /// Pack image latent [C, H, W] → patches [nPatches, patchDim] with spatial-first ordering.
    /// Z-Image patchify convention: permute(0,2,4,3,5,1) → (B,H//p,W//p,p,p,C) → flatten.
    /// Each 64-dim patch = [pos(0,0)_allC, pos(0,1)_allC, pos(1,0)_allC, pos(1,1)_allC].
    /// </summary>
    public static float[] PackLatentSpatialFirst(float[] latent, int c, int h, int w, int patchSize = 2)
    {
        int pH = h / patchSize, pW = w / patchSize;
        int patchDim = patchSize * patchSize * c;
        int nPatches = pH * pW;
        var packed = new float[nPatches * patchDim];

        for (int ph = 0; ph < pH; ph++)
        {
            for (int pw = 0; pw < pW; pw++)
            {
                int patchIdx = ph * pW + pw;
                int packOff  = patchIdx * patchDim;
                int flatIdx  = 0;
                for (int ky = 0; ky < patchSize; ky++)
                {
                    for (int kx = 0; kx < patchSize; kx++)
                    {
                        int ih = ph * patchSize + ky;
                        int iw = pw * patchSize + kx;
                        for (int ch = 0; ch < c; ch++)
                            packed[packOff + flatIdx++] = latent[ch * h * w + ih * w + iw];
                    }
                }
            }
        }
        return packed;
    }

    /// <summary>
    /// Unpack patches [nPatches, patchDim] → latent [C, H, W] with spatial-first ordering.
    /// Inverse of PackLatentSpatialFirst.
    /// </summary>
    public static float[] UnpackLatentSpatialFirst(float[] packed, int c, int h, int w, int patchSize = 2)
    {
        int pH = h / patchSize, pW = w / patchSize;
        int patchDim = patchSize * patchSize * c;
        var latent = new float[c * h * w];

        for (int ph = 0; ph < pH; ph++)
        {
            for (int pw = 0; pw < pW; pw++)
            {
                int patchIdx = ph * pW + pw;
                int packOff  = patchIdx * patchDim;
                int flatIdx  = 0;
                for (int ky = 0; ky < patchSize; ky++)
                {
                    for (int kx = 0; kx < patchSize; kx++)
                    {
                        int ih = ph * patchSize + ky;
                        int iw = pw * patchSize + kx;
                        for (int ch = 0; ch < c; ch++)
                            latent[ch * h * w + ih * w + iw] = packed[packOff + flatIdx++];
                    }
                }
            }
        }
        return latent;
    }

    /// <summary>Generate random Gaussian noise of given size using a seeded RNG.</summary>
    public static float[] SampleNoise(int size, int seed = -1)
    {
        var rng = seed >= 0 ? new Random(seed) : new Random();
        var noise = new float[size];
        for (int i = 0; i < size - 1; i += 2)
        {
            // Box-Muller transform
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            noise[i]     = (float)(mag * Math.Cos(2 * Math.PI * u2));
            noise[i + 1] = (float)(mag * Math.Sin(2 * Math.PI * u2));
        }
        if (size % 2 != 0)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            noise[size - 1] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        return noise;
    }
}
