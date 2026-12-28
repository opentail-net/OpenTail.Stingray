using OpenTail.Stingray.Audio.QwenTTS;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class QwenTtsTalkerWidthTests
{
    [Theory]
    [InlineData(1024)]
    [InlineData(2048)]
    public void AcceptsSupportedTalkerWidths(int width) => QwenTtsPipeline.ValidateTalkerWidth(width);

    [Theory]
    [InlineData(0)]
    [InlineData(512)]
    [InlineData(1536)]
    [InlineData(4096)]
    public void RejectsUnsupportedTalkerWidths(int width)
    {
        var error = Assert.Throws<NotSupportedException>(() => QwenTtsPipeline.ValidateTalkerWidth(width));
        Assert.Contains(width.ToString(), error.Message);
    }
}
