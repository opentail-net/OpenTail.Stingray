using OpenTail.Stingray.Audio.Vad;

namespace OpenTail.Stingray.Server.Voice;

/// <summary>Opens a voice detector for one connection; it keeps state between frames, so connections cannot share one. A type of its own so tests can replace it.</summary>
internal class VoiceDetectors
{
    /// <summary>The probability of speech in 512 samples at 16 kHz, or null when the Silero model is not on this machine.</summary>
    public virtual Func<float[], float>? Open() => SileroVad.TryLoadDefault() is { } vad ? frame => vad.ProcessFrame(frame) : null;
}
