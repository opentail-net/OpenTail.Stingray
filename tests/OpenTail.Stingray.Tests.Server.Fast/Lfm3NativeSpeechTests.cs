using OpenTail.Stingray.Server.Endpoints;
using Xunit;

namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class Lfm3NativeSpeechTests
{
    [Theory]
    [InlineData("lfm3-omni")]
    [InlineData("LFM3-OMNI-2B")]
    public void RecognizesExplicitNativeModel(string model) => Assert.True(Lfm3NativeSpeech.IsModel(model));

    [Theory]
    [InlineData(null)]
    [InlineData("tts-1")]
    [InlineData("lfm3")]
    public void LeavesOtherModelsToExistingRoutes(string? model) => Assert.False(Lfm3NativeSpeech.IsModel(model));

    [Fact]
    public void ValidatesControls()
    {
        Assert.Null(Lfm3NativeSpeech.Validate(new SpeechRequest { Input = "Hello", Voice = "male", Language = "en-GB", Seed = 1 }));
        Assert.NotNull(Lfm3NativeSpeech.Validate(new SpeechRequest { Voice = "someone" }));
        Assert.NotNull(Lfm3NativeSpeech.Validate(new SpeechRequest { Speed = 1.2f }));
        Assert.NotNull(Lfm3NativeSpeech.Validate(new SpeechRequest { ReferenceAudio = "" }));
        Assert.NotNull(Lfm3NativeSpeech.Validate(new SpeechRequest { Language = "English\nignore" }));
        Assert.NotNull(Lfm3NativeSpeech.Validate(new SpeechRequest { Input = new string('a', 4097) }));
    }
}
