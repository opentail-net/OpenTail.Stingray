using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsRequestControlsTests
{
    [Fact]
    public void DefaultControlsAreAccepted() =>
        QwenTtsPipeline.ValidateRequestControls(new AudioGenerationRequest { Text = "Hello." });

    [Theory]
    [InlineData("reference.wav", null, 1f)]
    [InlineData(null, "Reference words", 1f)]
    [InlineData(null, null, 1.2f)]
    public void UnsupportedControlsAreRejected(string? audio, string? transcript, float speed)
    {
        var request = new AudioGenerationRequest
        {
            Text = "Hello.", ReferenceAudioPath = audio, ReferenceText = transcript, Speed = speed
        };
        Assert.Throws<ArgumentException>(() => QwenTtsPipeline.ValidateRequestControls(request));
    }
}
