
namespace OpenTail.Stingray.Diffusion.StableDiffusion;

public enum DiffusionSchedulerType
{
    Euler,
    EulerAncestral,
    Ddim,
    DpmPlusPlus2M,
    DpmPlusPlus2MKarras,
    Lcm,
    /// <summary>DPM++ SDE: every step but the last runs the network twice, and adds fresh noise. The makers of the photo versions of SDXL Lightning recommend it.</summary>
    DpmPlusPlusSde,
    /// <summary><see cref="DpmPlusPlusSde"/> with the noise levels of Karras et al., over the model's whole range.</summary>
    DpmPlusPlusSdeKarras
}

/// <summary>
/// Matches diffusers' <c>EulerDiscreteScheduler.config.timestep_spacing</c> (Table 2 of
/// https://huggingface.co/papers/2305.08891). SDXL-Turbo's own <c>scheduler_config.json</c>
/// sets this to "trailing" (confirmed 2026-09-11 against the real
/// examples/diffusers/src/diffusers/schedulers/scheduling_euler_discrete.py source) -- the base
/// SDXL/SD1.5 default is "linspace", which is what this scheduler previously always used
/// regardless of checkpoint.
/// </summary>
public enum TimestepSpacing
{
    Linspace,
    Leading,
    Trailing
}

/// <summary>
/// Universal Discrete Scheduler supporting:
///   - Euler Discrete
///   - Euler Ancestral (stochastic)
///   - DDIM (deterministic inversion / step)
///   - DPM++ 2M / DPM++ 2M Karras (2nd order ODE solver)
///   - DPM++ SDE / DPM++ SDE Karras (2nd order, stochastic; diffusers' <c>DPMSolverSDEScheduler</c>)
/// Matching stable-diffusion.cpp:src/runtime/denoiser.hpp (sample_euler, sample_euler_ancestral, sample_dpmpp_2m)
/// </summary>
public sealed class EulerDiscreteScheduler
{
    public float[] Betas { get; }
    public float[] Alphas { get; }
    public float[] AlphasCumprod { get; }
    public float[] Sigmas { get; }
    public float[] Timesteps { get; }
    public int NumSteps { get; }

    private readonly DiffusionSchedulerType _schedulerType;
    private readonly float[] _allSigmas;

    public EulerDiscreteScheduler(int numInferenceSteps = 20, DiffusionSchedulerType schedulerType = DiffusionSchedulerType.Euler, float betaStart = 0.00085f, float betaEnd = 0.012f, int trainSteps = 1000, TimestepSpacing timestepSpacing = TimestepSpacing.Linspace, int stepsOffset = 0)
    {
        NumSteps = numInferenceSteps;
        _schedulerType = schedulerType;

        // 1. Generate 1000-step linear beta schedule
        Betas = new float[trainSteps];
        Alphas = new float[trainSteps];
        AlphasCumprod = new float[trainSteps];

        float start = MathF.Sqrt(betaStart);
        float end = MathF.Sqrt(betaEnd);
        float step = (end - start) / (trainSteps - 1);

        float cumprod = 1.0f;
        for (int i = 0; i < trainSteps; i++)
        {
            float linear = start + i * step;
            float beta = linear * linear;
            Betas[i] = beta;
            Alphas[i] = 1.0f - beta;
            cumprod *= Alphas[i];
            AlphasCumprod[i] = cumprod;
        }

        // Full trained sigmas
        var allSigmas = new float[trainSteps];
        for (int i = 0; i < trainSteps; i++)
        {
            float alphaBar = AlphasCumprod[i];
            allSigmas[i] = MathF.Sqrt((1f - alphaBar) / alphaBar);
        }
        _allSigmas = allSigmas;

        // 2. Select discrete timesteps & sigmas
        Timesteps = new float[numInferenceSteps];
        Sigmas = new float[numInferenceSteps + 1];

        // Real bug (found 2026-09-11 benchmarking SDXL-Turbo at steps=1): the "linspace" formula
        // below matches diffusers' real `np.linspace(0, num_train_timesteps - 1,
        // num_inference_steps)[::-1]` (scheduling_euler_discrete.py's "linspace" timestep_spacing,
        // the base SD1.5/SDXL default) for numInferenceSteps > 1 -- verified term-by-term: our
        // `stepRatio = (trainSteps-1) / (numInferenceSteps-1)` and `t = (numInferenceSteps-1-i) *
        // stepRatio` is algebraically the same value as linspace's reversed i-th term. But
        // numInferenceSteps == 1 divides by zero, producing an Infinity `stepRatio` and then
        // `0 * Infinity = NaN` for `t` -- a NaN sigma silently propagates through the whole
        // denoising loop and renders as a solid black image (confirmed: SDXL-Turbo at --steps 1
        // produced an 843-byte solid-black PNG on both CPU and Vulkan). numpy's own documented
        // behavior for `linspace(start, stop, num=1)` is to return `[start]` (here, `[0]`) rather
        // than raising or extrapolating a ratio -- so numInferenceSteps == 1 under "linspace"
        // resolves to timestep 0.
        //
        // Second real bug (found 2026-09-11, same investigation): SDXL-Turbo's own
        // scheduler_config.json sets timestep_spacing="trailing", not "linspace" -- confirmed
        // against the real diffusers source (scheduling_euler_discrete.py:423-430). Under
        // "trailing" the correct low-step-count timesteps land near the HIGH-noise end of the
        // schedule (t≈999 at steps=1), the opposite of what "linspace" (which this scheduler
        // always used before this fix, regardless of checkpoint) produces at low step counts --
        // this is the real root cause of SDXL-Turbo's 1-2 step "textured noise" output surviving
        // the earlier divide-by-zero fix. "trailing" naturally has no divide-by-zero at steps=1
        // (its ratio divides by numInferenceSteps, not numInferenceSteps-1).
        if (timestepSpacing == TimestepSpacing.Leading)
        {
            // Diffusers uses integer division and adds steps_offset after reversing.
            if (numInferenceSteps < 1 || numInferenceSteps > trainSteps || stepsOffset < 0 ||
                (long)(numInferenceSteps - 1) * (trainSteps / numInferenceSteps) + stepsOffset >= trainSteps)
                throw new ArgumentOutOfRangeException(nameof(stepsOffset), "Leading timesteps must be within the training schedule.");
            int ratio = trainSteps / numInferenceSteps;
            for (int i = 0; i < numInferenceSteps; i++)
            {
                int t = (numInferenceSteps - 1 - i) * ratio + stepsOffset;
                Timesteps[i] = t;
                InterpolateSigma(t, allSigmas, trainSteps, out Sigmas[i]);
            }
        }
        else if (timestepSpacing == TimestepSpacing.Trailing)
        {
            // diffusers: step_ratio = num_train_timesteps / num_inference_steps (float division);
            // timesteps = round(arange(num_train_timesteps, 0, -step_ratio)) - 1
            float stepRatio = (float)trainSteps / numInferenceSteps;
            for (int i = 0; i < numInferenceSteps; i++)
            {
                float raw = MathF.Round(trainSteps - i * stepRatio) - 1f;
                float t = MathF.Max(raw, 0f);
                Timesteps[i] = t;
                InterpolateSigma(t, allSigmas, trainSteps, out Sigmas[i]);
            }
        }
        else if (numInferenceSteps == 1)
        {
            // "linspace"/"leading" both degenerate to timestep 0 at a single step (see comment
            // above) -- "leading" itself isn't separately implemented yet, only "linspace" and
            // "trailing", since no checkpoint encountered so far needs "leading".
            Timesteps[0] = 0f;
            Sigmas[0] = allSigmas[0];
        }
        else
        {
            float stepRatio = (float)(trainSteps - 1) / (numInferenceSteps - 1);
            for (int i = 0; i < numInferenceSteps; i++)
            {
                float t = (numInferenceSteps - 1 - i) * stepRatio;
                Timesteps[i] = t;
                InterpolateSigma(t, allSigmas, trainSteps, out Sigmas[i]);
            }
        }
        Sigmas[numInferenceSteps] = 0f;

        // If Karras noise distribution requested, remap sigmas
        if (schedulerType is DiffusionSchedulerType.DpmPlusPlus2MKarras or DiffusionSchedulerType.DpmPlusPlusSdeKarras)
        {
            Sigmas = schedulerType == DiffusionSchedulerType.DpmPlusPlusSdeKarras
                ? BuildKarrasSigmas(numInferenceSteps, allSigmas[^1], allSigmas[0])
                : BuildKarrasSigmas(numInferenceSteps, Sigmas[0], Sigmas[^2]);
            // The model must be told the timestep that belongs to each new sigma, not the evenly spaced one.
            for (int i = 0; i < numInferenceSteps; i++)
                Timesteps[i] = SigmaToTimestep(Sigmas[i], allSigmas);
        }
    }

    private static void InterpolateSigma(float t, float[] allSigmas, int trainSteps, out float sigma)
    {
        int low = (int)MathF.Floor(t);
        int high = (int)MathF.Ceiling(t);
        float weight = t - low;

        float sigmaLow = allSigmas[Math.Clamp(low, 0, trainSteps - 1)];
        float sigmaHigh = allSigmas[Math.Clamp(high, 0, trainSteps - 1)];
        sigma = sigmaLow + weight * (sigmaHigh - sigmaLow);
    }

    /// <summary>The fractional timestep of a noise level, interpolated in log sigma (diffusers' <c>_sigma_to_t</c>).</summary>
    private static float SigmaToTimestep(float sigma, float[] allSigmas)
    {
        int low = Array.BinarySearch(allSigmas, sigma);
        if (low >= 0) return low;
        low = Math.Clamp(~low - 1, 0, allSigmas.Length - 2);
        float logLow = MathF.Log(allSigmas[low]), logHigh = MathF.Log(allSigmas[low + 1]);
        return low + Math.Clamp((MathF.Log(sigma) - logLow) / (logHigh - logLow), 0f, 1f);
    }

    private static float[] BuildKarrasSigmas(int numSteps, float sigmaMax, float sigmaMin, float rho = 7.0f)
    {
        var sigmas = new float[numSteps + 1];
        float invRho = 1.0f / rho;
        float minInv = MathF.Pow(sigmaMin, invRho);
        float maxInv = MathF.Pow(sigmaMax, invRho);

        for (int i = 0; i < numSteps; i++)
        {
            float ramp = numSteps > 1 ? (float)i / (numSteps - 1) : 0f;
            sigmas[i] = MathF.Pow(maxInv + ramp * (minInv - maxInv), rho);
        }
        sigmas[numSteps] = 0f;
        return sigmas;
    }

    /// <summary>
    /// Computes CFG guided noise prediction: e_cfg = e_uncond + guidance * (e_cond - e_uncond).
    /// </summary>
    public float[] CombineGuidance(float[] noiseCond, float[] noiseUncond, float guidanceScale)
    {
        var result = new float[noiseCond.Length];
        for (int i = 0; i < result.Length; i++)
        {
            float uncond = noiseUncond[i];
            float cond = noiseCond[i];
            result[i] = uncond + guidanceScale * (cond - uncond);
        }
        return result;
    }

    /// <summary>
    /// Sample random Gaussian noise vector scaled by initial sigmaMax.
    /// </summary>
    public float[] SampleNoise(int length, int seed = -1)
    {
        var noise = EulerFlowScheduler.SampleNoise(length, seed);
        float sigmaMax = Sigmas[0];
        for (int i = 0; i < noise.Length; i++)
            noise[i] *= sigmaMax;

        return noise;
    }

    /// <summary>
    /// Generates initial scaled Gaussian noise vector for the starting latent space.
    /// </summary>
    public float[] CreateInitialLatents(int batch, int channels, int height, int width, int seed = -1)
        => SampleNoise(batch * channels * height * width, seed);

    /// <summary>The step to begin with when a picture is drawn over with this strength: 0.8 leaves out the first of five. Without the small addition it did not, because
    /// 5 * (1 - 0.8f) is a hair below 1.</summary>
    public int StartStepFor(float strength) => Math.Clamp((int)(NumSteps * (1f - strength) + 1e-3f), 0, NumSteps - 1);

    /// <summary>
    /// Adds noise to initial latent at specified start step for img2img workflows.
    /// </summary>
    public float[] CreateNoisyLatent(float[] latent, float[] noise, int startStep)
    {
        // `noise` is unit-variance (CreateUnitNoise). CreateInitialLatents returns the same noise already scaled by the largest sigma,
        // for text-to-image; passing that here made every img2img sigma_max (about 14.6) times too noisy (found 2026-12-18).
        float sigma = Sigmas[Math.Clamp(startStep, 0, Sigmas.Length - 1)];
        var result = new float[latent.Length];
        for (int i = 0; i < latent.Length; i++)
            result[i] = latent[i] + noise[i] * sigma;
        return result;
    }

    /// <summary>Unit-variance Gaussian noise, unscaled: the input <see cref="CreateNoisyLatent"/> expects.</summary>
    public float[] CreateUnitNoise(int batch, int channels, int height, int width, int seed = -1)
    {
        var noise = SampleNoise(batch * channels * height * width, seed);
        float inverseSigmaMax = 1f / Sigmas[0];
        for (int i = 0; i < noise.Length; i++)
            noise[i] *= inverseSigmaMax;
        return noise;
    }

    private static float NextGaussian(Random rng)
    {
        double u1 = 1.0 - rng.NextDouble();
        double u2 = 1.0 - rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    /// <summary>
    /// Executes the denoising loop.
    /// predictNoise receives (scaledLatent, timestep) and returns predicted noise. <paramref name="seed"/> drives the noise an ancestral
    /// sampler adds at each step (-1: random). <paramref name="adjust"/> may change each prediction before it is used; it receives the latent, the predicted
    /// noise and the noise level (<see cref="InpaintMask.Hold"/>).
    /// </summary>
    public float[] Denoise(float[] initialLatent, Func<float[], float, float[]> predictNoise, Action<int, int>? progress = null, int startStep = 0, int seed = -1,
        Action<float[], float[], float>? adjust = null)
    {
        var x = (float[])initialLatent.Clone();
        int steps = NumSteps;
        // Not the seed itself: the starting noise uses that sequence, and the added noise must be independent of it.
        var rng = seed >= 0 ? new Random(seed ^ 0x5DEECE6) : new Random();
        float[]? oldDenoised = null;

        for (int i = startStep; i < steps; i++)
        {
            float sigma = Sigmas[i];
            float sigmaNext = Sigmas[i + 1];
            float timestep = Timesteps[i];

            // 1. Scale model input: x_in = x / sqrt(sigma^2 + 1)
            float cIn = 1f / MathF.Sqrt(sigma * sigma + 1f);
            var xIn = new float[x.Length];
            for (int j = 0; j < x.Length; j++)
                xIn[j] = x[j] * cIn;

            // 2. Predict noise
            var modelOut = predictNoise(xIn, timestep);
            adjust?.Invoke(x, modelOut, sigma);

            // 3. Step update based on scheduler algorithm
            if (_schedulerType is DiffusionSchedulerType.DpmPlusPlus2M or DiffusionSchedulerType.DpmPlusPlus2MKarras)
            {
                // DPM-Solver++ (2M) formulation (reference: stable-diffusion.cpp:sample_dpmpp_2m)
                // denoised estimate: d = x - sigma * modelOut
                var denoised = new float[x.Length];
                for (int j = 0; j < x.Length; j++)
                    denoised[j] = x[j] - sigma * modelOut[j];

                if (sigmaNext <= 0f)
                {
                    // Final step directly maps to denoised estimate
                    x = denoised;
                }
                else
                {
                    float t = -MathF.Log(sigma);
                    float tNext = -MathF.Log(sigmaNext);
                    float h = tNext - t;
                    float a = sigmaNext / sigma;
                    float b = MathF.Exp(-h) - 1.0f;

                    if (i == startStep || oldDenoised is null)
                    {
                        // 1st order Euler step on ODE
                        for (int j = 0; j < x.Length; j++)
                            x[j] = a * x[j] - b * denoised[j];
                    }
                    else
                    {
                        // 2nd order multi-step update
                        float tPrev = -MathF.Log(Sigmas[i - 1]);
                        float hLast = t - tPrev;
                        float r = hLast / h;
                        float w1 = 1.0f + 1.0f / (2.0f * r);
                        float w2 = 1.0f / (2.0f * r);

                        for (int j = 0; j < x.Length; j++)
                        {
                            float denoisedD = w1 * denoised[j] - w2 * oldDenoised[j];
                            x[j] = a * x[j] - b * denoisedD;
                        }
                    }
                }
                oldDenoised = denoised;
            }
            else if (_schedulerType is DiffusionSchedulerType.DpmPlusPlusSde or DiffusionSchedulerType.DpmPlusPlusSdeKarras)
            {
                x = DpmPlusPlusSdeStep(x, modelOut, sigma, sigmaNext, predictNoise, rng, adjust);
            }
            else if (_schedulerType == DiffusionSchedulerType.EulerAncestral)
            {
                // Euler Ancestral (stochastic)
                float sigmaUp = MathF.Sqrt(sigmaNext * sigmaNext * (sigma * sigma - sigmaNext * sigmaNext) / (sigma * sigma));
                float sigmaDown = MathF.Sqrt(sigmaNext * sigmaNext - sigmaUp * sigmaUp);
                float dt = sigmaDown - sigma;

                for (int j = 0; j < x.Length; j++)
                {
                    x[j] += modelOut[j] * dt;
                    if (sigmaUp > 0f)
                    {
                        x[j] += NextGaussian(rng) * sigmaUp;
                    }
                }
            }
            else if (_schedulerType == DiffusionSchedulerType.Ddim)
            {
                // DDIM Step update
                float dt = sigmaNext - sigma;
                for (int j = 0; j < x.Length; j++)
                    x[j] += modelOut[j] * dt;
            }
            else if (_schedulerType == DiffusionSchedulerType.Lcm)
            {
                // LCM: jump to the clean estimate, then add fresh noise for the next level (stable-diffusion.cpp sample_lcm).
                for (int j = 0; j < x.Length; j++)
                {
                    x[j] -= sigma * modelOut[j];
                    if (sigmaNext > 0f) x[j] += NextGaussian(rng) * sigmaNext;
                }
            }
            else
            {
                // Standard Discrete Euler: x_{t-1} = x_t + d_t * dt
                float dt = sigmaNext - sigma;
                for (int j = 0; j < x.Length; j++)
                    x[j] += modelOut[j] * dt;
            }

            progress?.Invoke(i + 1, steps);
        }

        return x;
    }

    /// <summary>
    /// One step of DPM++ SDE with eta 1 and the midpoint at half the way in log sigma, as in diffusers' <c>DPMSolverSDEScheduler</c> and k-diffusion's
    /// <c>sample_dpmpp_sde</c>. The noise of the whole step contains the noise of its first half: both are read off one Brownian path.
    /// </summary>
    private float[] DpmPlusPlusSdeStep(float[] x, float[] modelOut, float sigma, float sigmaNext, Func<float[], float, float[]> predictNoise, Random rng,
        Action<float[], float[], float>? adjust)
    {
        int n = x.Length;
        var denoised = new float[n];
        for (int j = 0; j < n; j++) denoised[j] = x[j] - sigma * modelOut[j];
        if (sigmaNext <= 0f) return denoised;

        float sigmaMid = MathF.Sqrt(sigma * sigmaNext);
        var (downMid, upMid) = AncestralStep(sigma, sigmaMid);
        var noise = new float[n];
        var mid = new float[n];
        float keep = downMid / sigma, cIn = 1f / MathF.Sqrt(sigmaMid * sigmaMid + 1f);
        var midIn = new float[n];
        for (int j = 0; j < n; j++)
        {
            noise[j] = NextGaussian(rng);
            mid[j] = keep * x[j] + (1f - keep) * denoised[j] + upMid * noise[j];
            midIn[j] = mid[j] * cIn;
        }

        var midOut = predictNoise(midIn, SigmaToTimestep(sigmaMid, _allSigmas));
        adjust?.Invoke(mid, midOut, sigmaMid);

        var (down, up) = AncestralStep(sigma, sigmaNext);
        keep = down / sigma;
        float first = MathF.Sqrt((sigma - sigmaMid) / (sigma - sigmaNext)), second = MathF.Sqrt((sigmaMid - sigmaNext) / (sigma - sigmaNext));
        var next = new float[n];
        for (int j = 0; j < n; j++)
            next[j] = keep * x[j] + (1f - keep) * (mid[j] - sigmaMid * midOut[j]) + up * (first * noise[j] + second * NextGaussian(rng));
        return next;
    }

    /// <summary>The noise level to go down to, and the noise to add there, so that the result has <paramref name="to"/>.</summary>
    private static (float Down, float Up) AncestralStep(float from, float to)
    {
        float up = MathF.Min(to, MathF.Sqrt(to * to * (from * from - to * to) / (from * from)));
        return (MathF.Sqrt(to * to - up * up), up);
    }
}
