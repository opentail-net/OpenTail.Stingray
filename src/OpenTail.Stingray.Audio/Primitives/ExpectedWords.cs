using System.Globalization;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Names and terms that a recording is expected to contain. While a recogniser picks its pieces one after the other, each piece that begins or goes on with one of them gets a bonus, so that
/// a close call goes to the expected spelling ("Zyphra" and not "Zephyr"). The rule is Fermion Research's for Phonon-2, by way of audio.cpp's <c>hotword_decoder.cpp</c> (Apache-2.0).
/// </summary>
public sealed class ExpectedWords
{
    /// <summary>More than this many are not read: every term pulls a little at all that is heard.</summary>
    public const int Most = 25;
    private const int Spellings = 6; // ways to put one term together from pieces

    /// <summary>
    /// How much a piece of an expected word gains. The makers use 2. Measured on 8 minutes of readers with six names in the list (2027-01-01): at 3, Phonon-2 spells two more of them right and Parakeet v3
    /// two, and nothing else changes for the worse; at 4, Parakeet v3 hears a name that nobody said and repeats itself after it.
    /// </summary>
    private const float Bonus = 3f;

    /// <summary>A place in the tree of pieces; the place to go on from when the next piece does not fit, which is the longest end of it that begins a term.</summary>
    private sealed class Place
    {
        public readonly Dictionary<int, Place> Next = [];
        public Place? Otherwise;
    }

    private readonly Place _start = new();
    private readonly int _blank;

    /// <param name="terms">The terms, each of one or more words.</param>
    /// <param name="pieces">The recogniser's vocabulary, "▁" before a new word.</param>
    /// <param name="blank">The id that stands for nothing new.</param>
    public ExpectedWords(IEnumerable<string> terms, IReadOnlyDictionary<string, int> pieces, int blank)
    {
        _blank = blank;
        int longest = pieces.Count == 0 ? 0 : pieces.Keys.Max(static piece => piece.Length);
        foreach (string term in terms.Select(static term => string.Join(' ', term.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))).Where(static term => term.Length > 0)
            .Distinct(StringComparer.OrdinalIgnoreCase).Take(Most))
            foreach (string written in new[] { term, term.ToLowerInvariant(), CultureInfo.InvariantCulture.TextInfo.ToTitleCase(term) }.Distinct())
                foreach (int[] spelling in Split("▁" + written.Replace(' ', '▁')))
                {
                    var at = _start;
                    foreach (int piece in spelling) at = at.Next.TryGetValue(piece, out var next) ? next : at.Next[piece] = new Place();
                }

        var open = new Queue<Place>([_start]);
        while (open.TryDequeue(out var place))
            foreach (var (piece, next) in place.Next)
            {
                next.Otherwise = place == _start ? _start : Step(place.Otherwise!, piece);
                open.Enqueue(next);
            }

        // The ways with the fewest pieces.
        IEnumerable<int[]> Split(string text)
        {
            var rest = new List<int[]>[text.Length + 1];
            rest[text.Length] = [[]];
            for (int from = text.Length - 1; from >= 0; from--)
            {
                var ways = new List<int[]>();
                for (int to = Math.Min(text.Length, from + longest); to > from; to--)
                    if (rest[to].Count > 0 && pieces.TryGetValue(text[from..to], out int piece) && piece != blank) ways.AddRange(rest[to].Select(way => (int[])[piece, .. way]));
                rest[from] = [.. ways.OrderBy(static way => way.Length).Take(Spellings)];
            }
            return rest[0];
        }
    }

    /// <summary>Where the pieces chosen so far have led to. Every recording starts with a new one.</summary>
    public struct State { internal object? Place; }

    /// <summary>The likeliest of the first <paramref name="count"/> ids once the expected ones have their bonus, which is added to <paramref name="logits"/>.</summary>
    public int Choose(Span<float> logits, int count, ref State state)
    {
        var at = (Place?)state.Place ?? _start;
        foreach (int piece in at.Next.Keys) logits[piece] += Bonus;
        int best = System.Numerics.Tensors.TensorPrimitives.IndexOfMax(logits[..count]);
        if (best != _blank) state.Place = Step(at, best);
        return best;
    }

    private Place Step(Place at, int piece)
    {
        for (; ; at = at.Otherwise!)
        {
            if (at.Next.TryGetValue(piece, out var next)) return next;
            if (at == _start) return _start;
        }
    }
}
