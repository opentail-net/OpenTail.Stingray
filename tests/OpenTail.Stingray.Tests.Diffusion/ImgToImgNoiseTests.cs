using OpenTail.Stingray.Diffusion.StableDiffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// Plan 6.1 (img2img): the noise an edit starts from. <c>CreateUnitNoise</c> is unit-variance, and <c>CreateNoisyLatent</c> adds the
/// start step's sigma times that noise. Before 2026-12-18 the img2img callers passed the text-to-image noise, which is already scaled by
/// the largest sigma, and every edit came out as noise.
/// </summary>
public sealed class ImgToImgNoiseTests
{
    [Fact]
    public void CreateUnitNoise_has_unit_variance()
    {
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 20);
        var noise = scheduler.CreateUnitNoise(1, 4, 64, 64, seed: 7);

        double mean = noise.Average(v => (double)v);
        double variance = noise.Average(v => (v - mean) * (v - mean));
        Assert.InRange(mean, -0.05, 0.05);
        Assert.InRange(variance, 0.9, 1.1);
    }

    [Fact]
    public void CreateNoisyLatent_adds_the_start_sigma_times_unit_noise()
    {
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 20);
        var clean = new float[256];
        Array.Fill(clean, 0.25f);
        var noise = scheduler.CreateUnitNoise(1, 4, 8, 8, seed: 3);

        int startStep = 12;
        var noisy = scheduler.CreateNoisyLatent(clean, noise, startStep);
        float sigma = scheduler.Sigmas[startStep];

        for (int i = 0; i < noisy.Length; i++)
            Assert.Equal(clean[i] + noise[i] * sigma, noisy[i], tolerance: 1e-5f);
    }

    [Fact]
    public void The_text_to_image_noise_is_scaled_by_the_largest_sigma_so_it_must_not_reach_CreateNoisyLatent()
    {
        // This is the old img2img input. Its variance is the largest sigma squared, which is the bug this test guards against.
        var scheduler = new EulerDiscreteScheduler(numInferenceSteps: 20);
        var scaled = scheduler.CreateInitialLatents(1, 4, 64, 64, seed: 7);
        double mean = scaled.Average(v => (double)v);
        double variance = scaled.Average(v => (v - mean) * (v - mean));
        Assert.True(variance > 10 * 10, "the text-to-image noise should be scaled by the largest sigma");
    }
}
