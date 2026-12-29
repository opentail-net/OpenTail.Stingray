using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Engine;

/// <summary>Request-local lookup over document token sequences. Matches never cross document boundaries.</summary>
internal sealed class DocumentLookupDraft
{
    private readonly Dictionary<uint, List<(int[] Tokens, int Position)>> _index = [];
    private readonly int _min;
    private readonly int _max;

    public DocumentLookupDraft(IEnumerable<IReadOnlyList<int>> documents, int min, int max, int tokenLimit = 65536)
    {
        if (min < 1 || max < min || tokenLimit < 0) throw new ArgumentOutOfRangeException(nameof(min));
        _min = min;
        _max = max;
        foreach (var document in documents)
        {
            int count = Math.Min(document.Count, tokenLimit);
            if (count < min + 1) continue;
            int[] tokens = new int[count];
            for (int i = 0; i < count; i++) tokens[i] = document[i];
            tokenLimit -= count;
            for (int i = 0; i + min < count; i++)
            {
                uint key = Key(tokens.AsSpan(i, min));
                if (!_index.TryGetValue(key, out var positions)) _index[key] = positions = [];
                if (positions.Count < 64) positions.Add((tokens, i));
            }
            if (tokenLimit == 0) break;
        }
    }

    private static uint Key(ReadOnlySpan<int> tokens)
    {
        uint hash = 2166136261;
        foreach (int token in tokens) hash = unchecked((hash ^ (uint)token) * 16777619);
        return hash;
    }

    public int[] Propose(ReadOnlySpan<int> history, int maxTokens)
    {
        if (maxTokens <= 0 || history.Length < _min) return [];
        if (!_index.TryGetValue(Key(history[^_min..]), out var positions)) return [];
        int bestMatch = 0, bestCount = 0;
        int[]? best = null;
        int start = 0;
        foreach (var (tokens, pos) in positions)
        {
            int match = 0;
            while (match < _max && match < history.Length && match < pos + _min
                && history[history.Length - match - 1] == tokens[pos + _min - match - 1]) match++;
            if (match < _min) continue;
            int count = Math.Min(maxTokens, tokens.Length - pos - _min);
            if (match > bestMatch || (match == bestMatch && count > bestCount))
            {
                bestMatch = match;
                bestCount = count;
                best = tokens;
                start = pos + _min;
            }
        }
        return best is null ? [] : best.AsSpan(start, bestCount).ToArray();
    }
}
