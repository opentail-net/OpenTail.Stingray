namespace OpenTail.Stingray.Audio;

/// <summary>Finds out who speaks when. It knows nothing of the words, so it goes with every speech recogniser.</summary>
public interface ISpeakerDiarizer : IDisposable
{
    /// <summary>The turns of one mono recording of any sample rate, in the order in which they start. Turns of different people may overlap.</summary>
    IReadOnlyList<SpeakerTurn> Diarize(ReadOnlySpan<float> samples, int sampleRate, CancellationToken cancellation = default);
}

/// <summary>A stretch in which one person speaks. Speaker 0 is the one who spoke first.</summary>
public readonly record struct SpeakerTurn(int Speaker, TimeSpan Start, TimeSpan End)
{
    /// <summary>A for speaker 0, B for speaker 1.</summary>
    public string Name => ((char)('A' + Speaker)).ToString();
}

/// <summary>Puts names to what was said.</summary>
public static class SpeakerNames
{
    /// <summary>A word at the very start or end of a turn may lie just outside it.</summary>
    private static readonly TimeSpan s_reach = TimeSpan.FromSeconds(0.5);

    /// <summary>The same segments, each with the name of whoever speaks longest within it, else of whoever speaks within half a second of it, the nearest first; else without a name.</summary>
    public static IReadOnlyList<SpeechSegment> Name(IReadOnlyList<SpeechSegment> segments, IReadOnlyList<SpeakerTurn> turns)
    {
        ArgumentNullException.ThrowIfNull(segments);
        ArgumentNullException.ThrowIfNull(turns);
        return [.. segments.Select(segment => segment with { Speaker = Who(segment, turns) })];
    }

    private static string? Who(SpeechSegment segment, IReadOnlyList<SpeakerTurn> turns)
    {
        // How long a turn and the segment have in common; below 0 it is the gap between them.
        long Common(SpeakerTurn turn) => Math.Min(turn.End.Ticks, segment.End.Ticks) - Math.Max(turn.Start.Ticks, segment.Start.Ticks);
        return turns.Where(turn => Common(turn) > 0).GroupBy(turn => turn.Name).OrderByDescending(person => person.Sum(Common)).FirstOrDefault()?.Key
            ?? turns.Where(turn => Common(turn) >= -s_reach.Ticks).OrderByDescending(Common).Select(turn => turn.Name).FirstOrDefault();
    }

    /// <summary>What one person says without a break as one segment, for reading: some recognisers give a segment for every word.</summary>
    public static IReadOnlyList<SpeechSegment> Join(IReadOnlyList<SpeechSegment> segments)
    {
        ArgumentNullException.ThrowIfNull(segments);
        var joined = new List<SpeechSegment>();
        foreach (var segment in segments)
            if (joined.Count > 0 && joined[^1] is var last && last.Speaker == segment.Speaker)
                joined[^1] = last with { End = segment.End, Text = last.Text.TrimEnd() + " " + segment.Text.TrimStart(), Tokens = [.. last.Tokens, .. segment.Tokens] };
            else joined.Add(segment with { Id = joined.Count, Text = segment.Text.Trim() });
        return joined;
    }
}
