using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsTalkerWidthTests
{
    [Fact]
    public void AcceptsTheSupportedTalkerWidth() => QwenTtsPipeline.ValidateTalkerWidth(1024);

    [Fact]
    public void RejectsTheUnsupportedTalkerWidthBeforeGeneration()
    {
        var error = Assert.Throws<NotSupportedException>(() => QwenTtsPipeline.ValidateTalkerWidth(2048));
        Assert.Contains("1.7B", error.Message);
    }
}
