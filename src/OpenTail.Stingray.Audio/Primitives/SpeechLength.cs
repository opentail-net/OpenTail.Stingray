using System.Text;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// How long a voice may keep going. The model ends its own speech; this limit only stops a run that never does,
/// so it has to be well above what the text needs, or the end of the text is cut off.
/// </summary>
public static class SpeechLength
{
    /// <summary>
    /// Steps allowed for <paramref name="text"/>: 4 seconds plus a quarter of a second for each UTF-8 byte, up to <paramref name="most"/>.
    /// Ordinary speech is about 15 bytes a second in English and in Chinese alike, so this leaves room for slow voices, pauses and spelled-out numbers.
    /// </summary>
    public static int MaxSteps(string text, double stepsPerSecond, int most) =>
        (int)Math.Min(most, Math.Ceiling((4 + Encoding.UTF8.GetByteCount(text) / 4.0) * stepsPerSecond));
}
