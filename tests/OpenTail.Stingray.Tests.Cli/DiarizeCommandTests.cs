using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Cli;

namespace OpenTail.Stingray.Tests.Cli;

public sealed class DiarizeCommandTests
{
    [Fact]
    public void Rttm_HasOneLineForEachTurn() => Assert.Equal(
        "SPEAKER our_meeting 1 0.45 2.04 <NA> <NA> A <NA> <NA>\nSPEAKER our_meeting 1 3661.00 0.01 <NA> <NA> C <NA> <NA>\n",
        DiarizeCommand.Rttm("our meeting", [new(0, TimeSpan.FromSeconds(0.45), TimeSpan.FromSeconds(2.49)), new(2, TimeSpan.FromSeconds(3661), TimeSpan.FromSeconds(3661.01))]));

    [Theory]
    [InlineData(65.25, "01:05.25")]
    [InlineData(3661, "1:01:01.00")]
    public void Clock_HasHoursOnlyWhenThereAreAny(double seconds, string text) => Assert.Equal(text, SttCommand.Clock(TimeSpan.FromSeconds(seconds)));

    [Fact]
    public void Stt_RefusesSpeakersWithoutTimes_AndAModelThatIsNotThere()
    {
        string wav = Path.GetTempFileName(); // never read: both are refused before
        try
        {
            Assert.Equal(1, new SttCommand().ExecuteInternal(new SttCommand.Settings { InputPath = wav, Speakers = true, NoTimestamps = true }));
            Assert.Equal(1, new SttCommand().ExecuteInternal(new SttCommand.Settings { InputPath = wav, Speakers = true, SpeakersModel = "no-such-model.gguf" }));
        }
        finally { File.Delete(wav); }
    }
}
