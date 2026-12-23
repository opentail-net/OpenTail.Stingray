using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class SpeechLengthTests
{
    [Theory]
    [InlineData("Yes.", 12.5, 2048, 63)]
    [InlineData("你好", 12.5, 2048, 69)]
    [InlineData("", 25, 1000, 100)]
    public void MaxSteps_AddsAQuarterOfASecondForEachByte(string text, double perSecond, int most, int expected) =>
        Assert.Equal(expected, SpeechLength.MaxSteps(text, perSecond, most));

    [Fact]
    public void MaxSteps_LeavesRoomForSlowSpeech_AndStopsAtTheModelsLimit()
    {
        string text = new('a', 300); // about 20 seconds when read aloud
        Assert.InRange(SpeechLength.MaxSteps(text, 1, int.MaxValue), 60, 90);
        Assert.Equal(1024, SpeechLength.MaxSteps(new string('a', 100_000), 21.5, 1024));
    }
}
