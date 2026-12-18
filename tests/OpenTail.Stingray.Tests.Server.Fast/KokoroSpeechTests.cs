namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Plan 3.2 (fix): the server opens Kokoro with its installed model and voice file, as <c>stingray speak</c> does. A voice that is
/// not installed is refused before any model is loaded (the full load is checked live: the reply's speech transcribes back as the reply).
/// </summary>
public sealed class KokoroSpeechTests
{
    [Fact]
    public void A_voice_that_is_not_installed_is_refused_with_the_model_unavailable_error()
    {
        var error = Assert.Throws<SpeechModelUnavailableException>(() => KokoroSpeech.Open("voice-that-does-not-exist"));
        Assert.Equal("kokoro-82m", error.ModelId);
    }
}
