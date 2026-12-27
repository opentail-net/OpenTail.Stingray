using OpenTail.Stingray.Diffusion.StableAudio;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

public sealed class StableAudioPingPongTests
{
    [Fact]
    public void ApplyPingPong_CombinesDenoisedEstimateAndFreshNoise()
    {
        float[] latent = [2f, -1f];
        StableAudioScheduleKernels.ApplyPingPong(latent, [0.5f, 2f], [4f, -3f], 0.8f, 0.25f);
        Assert.Equal(2.2f, latent[0], 5);
        Assert.Equal(-2.7f, latent[1], 5);
    }

    [Fact]
    public void ApplyPingPong_FinalStepReturnsDenoisedEstimate()
    {
        float[] latent = [2f, -1f];
        StableAudioScheduleKernels.ApplyPingPong(latent, [0.5f, 2f], [100f, -100f], 0.5f, 0f);
        Assert.Equal(new[] { 1.75f, -2f }, latent);
    }

    [Fact]
    public void ApplyPingPong_RejectsInvalidInputs()
    {
        Assert.Throws<ArgumentException>(() => StableAudioScheduleKernels.ApplyPingPong(new float[2], new float[1], new float[2], 1f, 0.5f));
        Assert.Throws<ArgumentOutOfRangeException>(() => StableAudioScheduleKernels.ApplyPingPong(new float[1], new float[1], new float[1], float.NaN, 0f));
        Assert.Throws<ArgumentOutOfRangeException>(() => StableAudioScheduleKernels.ApplyPingPong(new float[1], new float[1], new float[1], 0.2f, 0.3f));
    }
}
