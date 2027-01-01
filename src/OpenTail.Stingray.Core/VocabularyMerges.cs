namespace OpenTail.Stingray.Core;

/// <summary>
/// The merges of a byte-level BPE vocabulary that came without them. Training adds one token per merge, so a token's number is also the rank of the merge that made it, as in tiktoken's
/// files: a token put together from its letters with the lower numbers alone stops at the two parts it was made of.
/// </summary>
public static class VocabularyMerges
{
    /// <summary>The merges, "left right", in order.</summary>
    /// <param name="tokens">The vocabulary in order, without the special tokens at its end.</param>
    public static string[] Recover(ReadOnlySpan<string> tokens)
    {
        string[] words = tokens.ToArray();
        var ranks = new Dictionary<string, int>(words.Length, StringComparer.Ordinal);
        for (int i = 0; i < words.Length; i++) ranks.TryAdd(words[i], i);
        var merges = new string?[words.Length];
        Parallel.For(0, words.Length, () => new List<int>(), (id, _, ends) =>
        {
            string word = words[id];
            if (word.Length > 1 && SplitAt(word, id, ranks.GetAlternateLookup<ReadOnlySpan<char>>(), ends) is int at) merges[id] = $"{word.AsSpan(0, at)} {word.AsSpan(at)}";
            return ends;
        }, static _ => { });
        return [.. merges.OfType<string>()];
    }

    /// <summary>Where the last merge of a word was; null for one that the lower numbers do not lead to, such as a special token.</summary>
    private static int? SplitAt(string word, int id, Dictionary<string, int>.AlternateLookup<ReadOnlySpan<char>> ranks, List<int> ends)
    {
        ends.Clear();
        for (int i = 1; i <= word.Length; i++) ends.Add(i); // where each part ends
        while (ends.Count > 2)
        {
            int best = -1, lowest = id;
            for (int i = 0, from = 0; i + 1 < ends.Count; from = ends[i++])
                if (ranks.TryGetValue(word.AsSpan(from, ends[i + 1] - from), out int rank) && rank < lowest) (best, lowest) = (i, rank);
            if (best < 0) return null;
            ends.RemoveAt(best);
        }
        return ends[0];
    }
}
