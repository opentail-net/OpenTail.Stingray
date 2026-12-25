namespace OpenTail.Stingray.Server.Collections;

/// <summary>
/// Splits a document into overlapping character windows. The defaults are the ones measured in features plan 5.1: 1,200
/// characters, with 150 characters shared by neighbours so an answer that straddles a boundary is still whole in one chunk.
/// Windows never split a surrogate pair, and whitespace-only windows are dropped.
/// </summary>
public static class CollectionChunker
{
    public const int DefaultChunkChars = 1200;
    public const int DefaultOverlapChars = DefaultChunkChars / 8;

    /// <summary>
    /// The size where a reranker orders the pieces. On 30 questions over 57 pages (levers plan K, 2026-12-25) it put the answer among the first five as often as
    /// with 1,200 characters (28 of 30 both), in two thirds of the time and with a third less for the chat model to read. Without a reranker 800 is worse: 19 against 24.
    /// </summary>
    public const int DefaultChunkCharsForReranker = 800;

    /// <summary>What neighbours share for a chosen size: the same eighth as by default.</summary>
    public static int OverlapFor(int chunkChars) => chunkChars / 8;

    public static IReadOnlyList<string> Split(string text, int chunkChars = DefaultChunkChars, int overlapChars = DefaultOverlapChars)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (chunkChars <= 0) throw new ArgumentOutOfRangeException(nameof(chunkChars), "A chunk needs at least one character.");
        if (overlapChars < 0 || overlapChars >= chunkChars)
            throw new ArgumentOutOfRangeException(nameof(overlapChars), "The overlap must be smaller than the chunk.");

        var chunks = new List<string>();
        int start = 0;
        while (start < text.Length)
        {
            int end = Math.Min(text.Length, start + chunkChars);
            if (end < text.Length && end - 1 > start && char.IsHighSurrogate(text[end - 1])) end--; // keep a surrogate pair whole
            string piece = text.Substring(start, end - start);
            if (piece.Trim().Length > 0) chunks.Add(piece);
            if (end == text.Length) break;

            int next = end - overlapChars;
            if (next <= start) next = end; // a window must move forward
            if (next < text.Length && char.IsLowSurrogate(text[next])) next++;
            start = next;
        }
        return chunks;
    }
}
