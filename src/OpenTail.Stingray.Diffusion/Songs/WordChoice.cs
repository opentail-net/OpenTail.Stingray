using System.Numerics.Tensors;

namespace OpenTail.Stingray.Diffusion.Songs;

/// <summary>How a song model draws its next word.</summary>
/// <param name="Repetition">Divides the score of a word once for every time it stands among the last <paramref name="Window"/> words.</param>
/// <param name="AtLeast">So many words come before the end is allowed.</param>
/// <param name="AlwaysKept">The likeliest words that <paramref name="TopP"/> never removes.</param>
/// <param name="ShareOfAll">Whether <paramref name="TopP"/> is a share of all words, rather than of the <paramref name="TopK"/> likeliest.</param>
public sealed record WordSampling(float Temperature, float TopP, int TopK, float Repetition, int Window, int AtLeast = 0, int AlwaysKept = 1, bool ShareOfAll = false);

/// <summary>
/// Draws words from a range of the vocabulary, or a word that ends the phase. Repeats count: a word that stands three times in the window
/// is held back three times. Then the likeliest words are kept, first by number and then by their share.
/// </summary>
/// <param name="words">How many words the range has.</param>
internal sealed class WordChoice(WordSampling how, int words, int seed)
{
    private readonly Random _random = new(seed);
    private readonly Queue<int> _recent = new();
    private readonly int[] _times = new int[words];

    /// <summary>How many words were drawn, the end not counted.</summary>
    private int _drawn;

    /// <param name="scores">Of each word of the range; changed here.</param>
    /// <param name="ends">Scores of the words outside the range that end the phase. They are never among the recent ones.</param>
    /// <returns>The word's place in the range. An end's place is counted on from there.</returns>
    public int Next(Span<float> scores, ReadOnlySpan<float> ends = default)
    {
        if (how.Repetition != 1f)
            foreach (int word in _recent.Distinct())
            {
                float penalty = MathF.Pow(how.Repetition, _times[word]);
                scores[word] = scores[word] < 0 ? scores[word] * penalty : scores[word] / penalty;
            }
        int place = Draw(scores, _drawn >= how.AtLeast ? ends : default);
        if (place >= words) return place;

        _drawn++;
        _recent.Enqueue(place);
        _times[place]++;
        if (_recent.Count > how.Window) _times[_recent.Dequeue()]--;
        return place;
    }

    private int Draw(ReadOnlySpan<float> scores, ReadOnlySpan<float> ends)
    {
        if (how.Temperature <= 0)
        {
            int best = TensorPrimitives.IndexOfMax(scores), end = ends.IsEmpty ? -1 : TensorPrimitives.IndexOfMax(ends);
            return end >= 0 && ends[end] > scores[best] ? words + end : best;
        }

        // The likeliest TopK, best first. Equal scores at the limit are rare in numbers of this kind, and one of them is as good as the other.
        var likeliest = new PriorityQueue<int, float>(how.TopK + 1);
        for (int i = 0; i < words + ends.Length; i++)
        {
            float score = i < words ? scores[i] : ends[i - words];
            if (float.IsNegativeInfinity(score)) continue;
            if (likeliest.Count < how.TopK) likeliest.Enqueue(i, score);
            else if (likeliest.TryPeek(out _, out float least) && score > least) likeliest.EnqueueDequeue(i, score);
        }
        int kept = likeliest.Count;
        var places = new int[kept];
        var chance = new double[kept];
        for (int i = kept - 1; i >= 0; i--)
        {
            likeliest.TryDequeue(out places[i], out float score);
            chance[i] = score / how.Temperature;
        }
        double top = chance[0], sum = 0;
        for (int i = 0; i < kept; i++) sum += chance[i] = Math.Exp(chance[i] - top);
        if (how.ShareOfAll)
        {
            sum = 0;
            foreach (float score in scores) sum += Math.Exp(score / how.Temperature - top);
            foreach (float score in ends) sum += Math.Exp(score / how.Temperature - top);
        }

        // A word goes when those before it already make up more than TopP.
        double before = 0;
        int last = 0;
        while (last < kept && (last < how.AlwaysKept || before <= how.TopP * sum)) before += chance[last++];

        double at = _random.NextDouble() * before;
        for (int i = 0; i < last; i++)
            if ((at -= chance[i]) < 0) return places[i];
        return places[last - 1];
    }
}
