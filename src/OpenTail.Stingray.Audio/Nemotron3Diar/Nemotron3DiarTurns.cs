namespace OpenTail.Stingray.Audio.Nemotron3Diar;

/// <summary>One stretch of one speaker's activity, in 10 ms output frames; the end is exclusive.</summary>
internal readonly record struct Nemotron3DiarFrameTurn(int Speaker, int StartFrame, int EndFrame);

/// <summary>Turns from the per-frame speaker activity, as the reference decodes them.</summary>
internal static class Nemotron3DiarTurns
{
    /// <summary>The activity threshold, the minimum length and the padding the reference uses by default.</summary>
    public const float DefaultThreshold = 0.5F;
    public const int DefaultMinFrames = 0;
    public const int DefaultPadFrames = 0;

    /// <summary>
    /// Turns of every speaker from a [frames, speakers] activity timeline. A turn starts at the first frame at or above
    /// <paramref name="threshold"/> and ends before the first frame below it; a turn still open at the last frame is closed
    /// there. Each turn grows by <paramref name="padFrames"/> on both sides, clipped to the timeline, and is dropped when it
    /// is shorter than <paramref name="minFrames"/> after padding. The result is ordered by start, then speaker.
    /// </summary>
    public static IReadOnlyList<Nemotron3DiarFrameTurn> Decode(
        ReadOnlySpan<float> probabilities,
        int frames,
        int speakers,
        float threshold = DefaultThreshold,
        int minFrames = DefaultMinFrames,
        int padFrames = DefaultPadFrames)
    {
        if (frames < 0 || speakers <= 0 || probabilities.Length < frames * speakers)
            throw new ArgumentException("The activity timeline is smaller than its frame and speaker counts.");
        if (threshold < 0F || threshold > 1F || minFrames < 0 || padFrames < 0)
            throw new ArgumentOutOfRangeException(nameof(threshold), "Turn thresholds and lengths are out of range.");

        var turns = new List<Nemotron3DiarFrameTurn>();
        for (int speaker = 0; speaker < speakers; speaker++)
        {
            int start = -1;
            for (int frame = 0; frame <= frames; frame++)
            {
                bool active = frame < frames && probabilities[frame * speakers + speaker] >= threshold;
                if (active && start < 0)
                {
                    start = frame;
                }
                else if (!active && start >= 0)
                {
                    int paddedStart = Math.Max(0, start - padFrames);
                    int paddedEnd = Math.Min(frames, frame + padFrames);
                    if (paddedEnd - paddedStart >= minFrames)
                        turns.Add(new Nemotron3DiarFrameTurn(speaker, paddedStart, paddedEnd));
                    start = -1;
                }
            }
        }
        turns.Sort((left, right) => left.StartFrame != right.StartFrame
            ? left.StartFrame.CompareTo(right.StartFrame)
            : left.Speaker.CompareTo(right.Speaker));
        return turns;
    }
}
