using System.Text;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>
/// Keyword scoring (BM25) over a collection's stored chunk text. It adds candidates to a query's pool that the vector search
/// can rank out of reach (features plan 5.4): a question about "CPU threads" finds a chunk that only says STINGRAY_CPU_THREADS,
/// because an identifier with underscores is one token and also its parts. Stop words are dropped.
/// </summary>
internal static class KeywordIndex
{
    private const double K1 = 1.2;
    private const double B = 0.75;

    private static readonly HashSet<string> StopWords = new(StringComparer.Ordinal)
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does", "for", "from", "how", "i", "in",
        "is", "it", "its", "many", "much", "of", "on", "or", "that", "the", "their", "this", "to", "use", "used", "uses", "using",
        "was", "what", "when", "where", "which", "who", "why", "with", "you", "your",
    };

    /// <summary>
    /// The lowercase terms of <paramref name="text"/>: runs of letters, digits and underscores, stop words dropped. A run with
    /// underscores is also split into its parts, so STINGRAY_CPU_THREADS gives the terms stingray_cpu_threads, stingray, cpu, threads.
    /// </summary>
    internal static List<string> Tokenize(string text)
    {
        var terms = new List<string>();
        var word = new StringBuilder();
        for (int i = 0; i <= text.Length; i++)
        {
            char c = i < text.Length ? text[i] : ' ';
            if (char.IsAsciiLetterOrDigit(c) || c == '_')
            {
                word.Append(char.ToLowerInvariant(c));
                continue;
            }
            if (word.Length > 0)
            {
                AddWord(word.ToString(), terms);
                word.Clear();
            }
        }
        return terms;
    }

    private static void AddWord(string word, List<string> terms)
    {
        if (word.Contains('_'))
        {
            if (!StopWords.Contains(word)) terms.Add(word);
            foreach (string part in word.Split('_', StringSplitOptions.RemoveEmptyEntries))
                if (!StopWords.Contains(part)) terms.Add(part);
            return;
        }
        if (!StopWords.Contains(word)) terms.Add(word);
    }

    /// <summary>
    /// The chunks that share a query term, best BM25 score first, at most <paramref name="count"/>. A chunk that shares no term with
    /// the query is not returned, so the result can be shorter than <paramref name="count"/>, or empty.
    /// </summary>
    internal static List<CollectionChunk> TopChunks(IReadOnlyList<CollectionChunk> chunks, string query, int count)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        ArgumentNullException.ThrowIfNull(query);
        if (count <= 0 || chunks.Count == 0) return [];
        var queryTerms = new HashSet<string>(Tokenize(query), StringComparer.Ordinal);
        if (queryTerms.Count == 0) return [];

        var frequencies = new List<Dictionary<string, int>>(chunks.Count);
        var lengths = new int[chunks.Count];
        var documentFrequency = new Dictionary<string, int>(StringComparer.Ordinal);
        long totalLength = 0;
        for (int i = 0; i < chunks.Count; i++)
        {
            List<string> terms = Tokenize(chunks[i].Text);
            lengths[i] = terms.Count;
            totalLength += terms.Count;
            var frequency = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (string term in terms)
                if (queryTerms.Contains(term))
                    frequency[term] = frequency.GetValueOrDefault(term) + 1;
            frequencies.Add(frequency);
            foreach (string term in frequency.Keys)
                documentFrequency[term] = documentFrequency.GetValueOrDefault(term) + 1;
        }

        double averageLength = Math.Max(1.0, totalLength / (double)chunks.Count);
        int n = chunks.Count;
        var scored = new List<(int Index, double Score)>();
        for (int i = 0; i < chunks.Count; i++)
        {
            double score = 0;
            double norm = K1 * (1 - B + B * lengths[i] / averageLength);
            foreach (var (term, tf) in frequencies[i])
            {
                double df = documentFrequency[term];
                double idf = Math.Log(1 + (n - df + 0.5) / (df + 0.5));
                score += idf * tf * (K1 + 1) / (tf + norm);
            }
            if (score > 0) scored.Add((i, score));
        }

        return scored
            .OrderByDescending(s => s.Score)
            .ThenBy(s => s.Index)
            .Take(count)
            .Select(s => chunks[s.Index])
            .ToList();
    }
}
