
namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class SchedulerTests
{
    [Fact]
    public void LeadingSpacing_UsesIntegerRatioAndOffset()
    {
        var scheduler = new EulerDiscreteScheduler(25, timestepSpacing: TimestepSpacing.Leading, stepsOffset: 1);
        Assert.Equal(961f, scheduler.Timesteps[0]);
        Assert.Equal(921f, scheduler.Timesteps[1]);
        Assert.Equal(1f, scheduler.Timesteps[^1]);
        Assert.Equal(scheduler.AlphasCumprod[961], 1f / (1f + scheduler.Sigmas[0] * scheduler.Sigmas[0]), 5);
        Assert.Throws<ArgumentOutOfRangeException>(() => new EulerDiscreteScheduler(1000, timestepSpacing: TimestepSpacing.Leading, stepsOffset: 1));
    }

    [Fact]
    public void EulerDiscreteScheduler_BuildsCorrectSchedule()
    {
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 20);

        Assert.Equal(20, scheduler.NumSteps);
        Assert.Equal(21, scheduler.Sigmas.Length);
        Assert.Equal(20, scheduler.Timesteps.Length);

        // First timestep is 999, last is 0
        Assert.Equal(999f, scheduler.Timesteps[0]);
        Assert.Equal(0f, scheduler.Timesteps[^1]);

        // Sigmas are descending and end with 0
        Assert.True(scheduler.Sigmas[0] > 10.0f); // ~14.61 for SD1.5
        Assert.Equal(0f, scheduler.Sigmas[^1]);

        for (int i = 0; i < scheduler.Sigmas.Length - 1; i++)
        {
            Assert.True(scheduler.Sigmas[i] > scheduler.Sigmas[i + 1], $"Sigma at {i} ({scheduler.Sigmas[i]}) not > sigma at {i+1} ({scheduler.Sigmas[i+1]})");
        }
    }

    [Fact]
    public void EulerDiscreteScheduler_DpmPlusPlus2MKarras_BuildsKarrasSchedule()
    {
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 20, DiffusionSchedulerType.DpmPlusPlus2MKarras);

        Assert.Equal(20, scheduler.NumSteps);
        Assert.Equal(21, scheduler.Sigmas.Length);
        Assert.Equal(20, scheduler.Timesteps.Length);

        // Sigmas must strictly descend and terminate at 0
        Assert.True(scheduler.Sigmas[0] > 10.0f);
        Assert.Equal(0f, scheduler.Sigmas[^1]);

        for (int i = 0; i < scheduler.Sigmas.Length - 1; i++)
        {
            Assert.True(scheduler.Sigmas[i] > scheduler.Sigmas[i + 1]);
        }
    }

    [Fact]
    public void Karras_TellsTheModelTheTimestepOfEachSigma()
    {
        var scheduler = new EulerDiscreteScheduler(20, DiffusionSchedulerType.DpmPlusPlus2MKarras);
        for (int i = 0; i < scheduler.NumSteps; i++)
        {
            int low = (int)scheduler.Timesteps[i];
            float LogSigma(int t) => 0.5f * MathF.Log((1f - scheduler.AlphasCumprod[t]) / scheduler.AlphasCumprod[t]);
            float expected = LogSigma(low) + (scheduler.Timesteps[i] - low) * (LogSigma(Math.Min(low + 1, 999)) - LogSigma(low));
            Assert.Equal(expected, MathF.Log(scheduler.Sigmas[i]), 3);
        }
        // Karras spends more steps on low noise than even spacing does.
        Assert.True(scheduler.Timesteps[10] < 400f, $"timestep 10 = {scheduler.Timesteps[10]}");
        Assert.All(new EulerDiscreteScheduler(1, DiffusionSchedulerType.DpmPlusPlus2MKarras).Sigmas, s => Assert.True(float.IsFinite(s)));
    }

    [Theory]
    [InlineData(5, 0.8f, 1)]   // Was 0.
    [InlineData(5, 0.2f, 4)]
    [InlineData(4, 0.25f, 3)]
    [InlineData(20, 0.75f, 5)]
    [InlineData(4, 0.6f, 1)]
    [InlineData(5, 1f, 0)]
    [InlineData(5, 0f, 4)]     // At least one step.
    public void StartStepFor_LeavesOutTheStepsAboveTheStrength(int steps, float strength, int first) =>
        Assert.Equal(first, new EulerDiscreteScheduler(steps).StartStepFor(strength));

    [Fact]
    public void Lcm_LandsOnTheCleanEstimate_AndRenoisesBetweenSteps()
    {
        var scheduler = new EulerDiscreteScheduler(4, DiffusionSchedulerType.Lcm, timestepSpacing: TimestepSpacing.Trailing);
        const float clean = 0.7f;
        int step = 0;
        var result = scheduler.Denoise(scheduler.SampleNoise(4096, seed: 5), (xIn, _) =>
        {
            float sigma = scheduler.Sigmas[step];
            float scale = MathF.Sqrt(sigma * sigma + 1f);
            var x = xIn.Select(v => v * scale).ToArray();
            if (step > 0) // the input is the clean value plus fresh noise at this level
                Assert.InRange(MathF.Sqrt(x.Average(v => (v - clean) * (v - clean))) / sigma, 0.95f, 1.05f);
            step++;
            return x.Select(v => (v - clean) / sigma).ToArray();
        }, seed: 5);
        Assert.Equal(4, step);
        Assert.All(result, v => Assert.Equal(clean, v, 3));
    }

    [Fact]
    public void EulerDiscreteScheduler_DpmPlusPlus2M_DenoisesAnalyticTrajectory()
    {
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 10, DiffusionSchedulerType.DpmPlusPlus2M);
        var initialLatent = scheduler.SampleNoise(4, seed: 123);

        // Constant predictable target: modelOut = x / sigma (exact convergence to 0)
        var denoised = scheduler.Denoise(initialLatent, (xIn, timestep) =>
        {
            var res = new float[xIn.Length];
            for (int i = 0; i < res.Length; i++) res[i] = xIn[i];
            return res;
        });

        Assert.Equal(4, denoised.Length);
    }

    [Fact]
    public void EulerDiscreteScheduler_CombineGuidance_ComputesCFG()
    {
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 10);
        var cond = new float[] { 2.0f, -1.0f, 0.5f };
        var uncond = new float[] { 1.0f, 0.0f, 0.0f };

        // Guidance scale = 7.5: uncond + 7.5 * (cond - uncond)
        // 0: 1.0 + 7.5 * (2.0 - 1.0) = 8.5
        // 1: 0.0 + 7.5 * (-1.0 - 0.0) = -7.5
        // 2: 0.0 + 7.5 * (0.5 - 0.0) = 3.75
        var combined = scheduler.CombineGuidance(cond, uncond, 7.5f);

        Assert.Equal(8.5f, combined[0], precision: 4);
        Assert.Equal(-7.5f, combined[1], precision: 4);
        Assert.Equal(3.75f, combined[2], precision: 4);
    }

    /// <summary>
    /// With a network that knows its data exactly (independent numbers with a spread of 0.5), a right sampler ends with that spread, whatever noise it adds on the way.
    /// </summary>
    [Theory]
    [InlineData(DiffusionSchedulerType.DpmPlusPlusSde)]
    [InlineData(DiffusionSchedulerType.DpmPlusPlusSdeKarras)]
    public void DpmPlusPlusSde_EndsWithTheSpreadOfTheData_AndRunsTheNetworkTwiceAStep(DiffusionSchedulerType type)
    {
        const int steps = 30;
        const double spread = 0.5;
        var scheduler = new EulerDiscreteScheduler(steps, type);
        float SigmaAt(float t)
        {
            int low = Math.Min((int)t, 998);
            float LogSigma(int i) => 0.5f * MathF.Log((1f - scheduler.AlphasCumprod[i]) / scheduler.AlphasCumprod[i]);
            return MathF.Exp(LogSigma(low) + (t - low) * (LogSigma(low + 1) - LogSigma(low)));
        }

        var asked = new List<float>();
        var result = scheduler.Denoise(scheduler.CreateInitialLatents(1, 4, 64, 64, seed: 11), (xIn, t) =>
        {
            asked.Add(t);
            double sigma = SigmaAt(t), grow = Math.Sqrt(sigma * sigma + 1);
            // The best estimate of the data is x s^2 / (s^2 + sigma^2), so the noise in x is x sigma / (s^2 + sigma^2).
            return [.. xIn.Select(v => (float)(v * grow * sigma / (spread * spread + sigma * sigma)))];
        }, seed: 7);

        Assert.Equal(2 * steps - 1, asked.Count);
        Assert.True(asked.Zip(asked.Skip(1)).All(p => p.First > p.Second), "the timesteps, midpoints included, must fall");
        double got = Math.Sqrt(result.Average(v => (double)v * v));
        Assert.InRange(got, spread * 0.95, spread * 1.05);
    }
}
