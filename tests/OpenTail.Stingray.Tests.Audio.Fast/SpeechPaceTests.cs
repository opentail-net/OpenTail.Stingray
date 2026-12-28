using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class SpeechPaceTests
{
    private const int Rate = 24000;

    /// <summary>A second of a voice-like tone: a pitch and four overtones.</summary>
    private static float[] Voice(float pitch) =>
        [.. Enumerable.Range(0, Rate).Select(i => Enumerable.Range(1, 5).Sum(k => 0.3f / k * MathF.Sin(2 * MathF.PI * pitch * k * i / Rate)))];

    [Theory]
    [InlineData(85f, 1.136f)]
    [InlineData(210f, 1.136f)]
    [InlineData(210f, 1.5f)]
    [InlineData(330f, 1.06f)]
    public void SlowerSpeech_KeepsItsPitchAndItsLevel(float pitch, float times)
    {
        float[] sound = Voice(pitch), slower = SpeechPace.Stretch(sound, Rate, times);
        Assert.Equal((int)(Rate * (double)times), slower.Length);

        var middle = slower.AsSpan(Rate / 10, Rate * 4 / 5).ToArray();
        int upward = Enumerable.Range(1, middle.Length - 1).Count(i => middle[i - 1] < 0 && middle[i] >= 0);
        Assert.Equal(pitch, upward / 0.8, pitch * 0.02);
        Assert.Equal(Level(sound), Level(middle), 0.03 * Level(sound));
        // No click where two pieces meet: no step is larger than the largest one in the sound itself.
        Assert.InRange(LargestStep(middle), 0, LargestStep(sound) * 1.1);
    }

    [Fact]
    public void TheSameLength_AndAVeryShortSound_StayAsTheyAre()
    {
        float[] sound = Voice(210);
        Assert.Equal(sound, SpeechPace.Stretch(sound, Rate, 1f));
        Assert.Equal(sound[..100], SpeechPace.Stretch(sound[..100], Rate, 1.2f));
        Assert.Empty(SpeechPace.Stretch([], Rate, 1.2f));
        Assert.All(SpeechPace.Stretch(new float[Rate], Rate, 1.2f), x => Assert.Equal(0f, x));
    }

    private static double Level(float[] sound) => Math.Sqrt(sound.Average(x => (double)x * x));
    private static double LargestStep(float[] sound) => Enumerable.Range(1, sound.Length - 1).Max(i => Math.Abs(sound[i] - sound[i - 1]));
}
