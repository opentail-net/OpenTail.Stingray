using OpenTail.Stingray.Audio.Vad;

namespace OpenTail.Stingray.Server.Voice;

/// <summary>Opens a voice detector for one connection; it keeps state between frames, so connections cannot share one. A type of its own so tests can replace it.</summary>
internal class VoiceDetectors
{
    /// <summary>The probability of speech in 512 samples at 16 kHz, or null when the Silero model is not on this machine.</summary>
    public virtual Func<float[], float>? Open() => SileroVad.TryLoadDefault() is { } vad ? frame => vad.ProcessFrame(frame) : null;

    private readonly Lazy<SmartTurn?> _smartTurn = new(SmartTurn.TryLoadDefault);

    /// <summary>The probability that the speaker of a turn (16 kHz) has finished, or null when Smart Turn is not on this machine. All connections share the model.</summary>
    public virtual Func<float[], float>? OpenTurnEnd() => _smartTurn.Value is { } turn ? said => turn.Finished(said) : null;
}
