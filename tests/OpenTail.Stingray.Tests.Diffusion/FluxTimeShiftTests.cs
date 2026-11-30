using System.Collections.Generic;
using OpenTail.Stingray.Diffusion;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>
/// FLUX.1 schedule shift against BFL's own code (examples/flux/src/flux/sampling.py: get_lin_function, time_shift,
/// get_schedule with shift=True for dev, shift=False for schnell). The golden values were evaluated with CPython
/// (math module only) from those formulas; no weights are needed, so this runs in every suite.
/// </summary>
public sealed class FluxTimeShiftTests
{
    private const double Tolerance = 1e-5;

    [Theory]
    [InlineData(256, 1.6487212707001282)]   // mu = 0.5
    [InlineData(1024, 1.8776105792643432)]  // 512x512: mu = 0.63
    [InlineData(4096, 3.158192909689767)]   // 1024x1024: mu = 1.15
    public void DevShift_MatchesBflGetSchedule(int imageSeqLen, double expected)
    {
        float shift = ImagePipeline.FluxTimeShift(guidanceDistilled: true, imageSeqLen);
        Assert.InRange((double)shift, expected - Tolerance, expected + Tolerance);
    }

    // Regression (2026-11-30): city96's dev GGUF has guidance_in tensors and no flux.guidance_embed key. Detection must read the tensors.
    [Fact]
    public void DevCheckpoint_IsDetectedFromGuidanceTensors_WithoutMetadataKey()
    {
        var meta = new Dictionary<string, object>();
        Assert.True(FluxParams.FromMetadata(meta, hasGuidanceTensors: true).HasGuidanceIn);
        Assert.False(FluxParams.FromMetadata(meta, hasGuidanceTensors: false).HasGuidanceIn);
    }

    [Fact]
    public void GuidanceMetadataKey_StillMarksDev()
    {
        var meta = new Dictionary<string, object> { ["flux.guidance_embed"] = true };
        Assert.True(FluxParams.FromMetadata(meta).HasGuidanceIn);
    }

    [Fact]
    public void SchnellDoesNotShift()
    {
        Assert.Equal(1f, ImagePipeline.FluxTimeShift(guidanceDistilled: false, imageSeqLen: 1024));
    }

    [Fact]
    public void DevSchedule_At512_MatchesBflTimesteps()
    {
        // BFL: timesteps = linspace(1, 0, steps + 1), shifted by time_shift(mu, 1, t); the sampler uses the first `steps` values.
        double[] expected = { 1.0, 0.8492348306829303, 0.6524894621927445, 0.38494474881746926 };
        var scheduler = EulerFlowScheduler.Linear(4, ImagePipeline.FluxTimeShift(guidanceDistilled: true, imageSeqLen: 1024));
        float[] actual = scheduler.Timesteps.ToArray();

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange((double)actual[i], expected[i] - Tolerance, expected[i] + Tolerance);
    }
}
