using OpenTail.Stingray.Audio.CosyVoice;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class CosyVoice2FlowTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(10)]
    [InlineData(20)]
    public void CosineSchedule_SpansTheFullIntegrationInterval(int steps)
    {
        var times = CosyVoiceCfmDecoder.CosineSchedule(steps);
        Assert.Equal(steps + 1, times.Length);
        Assert.Equal(0f, times[0]);
        Assert.InRange(times[^1], 0.999999f, 1.000001f);
        for (int i = 1; i < times.Length; i++)
            Assert.True(times[i] > times[i - 1]);
    }

    [Fact]
    public void CosineSchedule_RejectsZeroSteps()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => CosyVoiceCfmDecoder.CosineSchedule(0));
    }

    [Fact]
    public void Guidance_CombinesConditionalAndUnconditionalVelocities()
    {
        float[] conditional = [2f, -1f];
        CosyVoiceCfmDecoder.ApplyGuidance(conditional, [1f, 3f]);
        Assert.InRange(conditional[0], 2.69999f, 2.70001f);
        Assert.InRange(conditional[1], -3.80001f, -3.79999f);
    }

    [Fact]
    public void SpeechTokenizer_SilenceUsesActualLogMelMaximum()
    {
        var (mel, frames) = CosyVoiceSpeechTokenizer.ExtractMel(new float[1600]);
        Assert.Equal(10, frames);
        Assert.All(mel, value => Assert.InRange(value, -1.50001f, -1.49999f));
    }

    [Fact]
    public void SpeechTokenizer_RejectsInputTooShortForReflectPadding()
    {
        var (mel, frames) = CosyVoiceSpeechTokenizer.ExtractMel(new float[200]);
        Assert.Empty(mel);
        Assert.Equal(0, frames);
    }
}
