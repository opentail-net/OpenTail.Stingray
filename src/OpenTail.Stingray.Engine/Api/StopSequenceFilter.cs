#nullable enable

using System.Runtime.CompilerServices;
using System.Text;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Executors;

/// <summary>
/// Library-side stop-sequence enforcement for <see cref="SamplingParams.StopSequences"/>:
/// wraps an engine chunk stream, searches answer text only, holds back a suffix that could
/// still become a stop string split across chunks, emits text before the earliest match,
/// then cancels generation (not just hides it). Mirrors the server's StopSequences.Apply
/// semantics so library and server callers get the same behaviour. Empty stop strings are
/// refused loudly instead of matching everywhere.
/// </summary>
internal static class StopSequenceFilter
{
    public static IAsyncEnumerable<GenerateChunk> Apply(
        IReadOnlyList<string>? stops,
        Func<CancellationToken, IAsyncEnumerable<GenerateChunk>> source,
        CancellationToken cancellationToken)
    {
        if (stops is not { Count: > 0 }) return source(cancellationToken);
        foreach (string stop in stops)
            if (string.IsNullOrEmpty(stop))
                throw new ArgumentException("StopSequences must not contain null or empty strings.", nameof(stops));
        return Run(stops, source, cancellationToken);
    }

    private static async IAsyncEnumerable<GenerateChunk> Run(
        IReadOnlyList<string> stops,
        Func<CancellationToken, IAsyncEnumerable<GenerateChunk>> source,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var pending = new StringBuilder();
        var enumerator = source(linked.Token).GetAsyncEnumerator(linked.Token);
        try
        {
            while (true)
            {
                GenerateChunk chunk;
                try
                {
                    if (!await enumerator.MoveNextAsync()) break;
                    chunk = enumerator.Current;
                }
                catch (OperationCanceledException) when (linked.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
                {
                    break; // we cancelled the engine ourselves after a match
                }

                if (chunk.Kind != GenerateChunkKind.Text)
                {
                    if (chunk.Kind == GenerateChunkKind.Stop && pending.Length > 0)
                    {
                        yield return new GenerateChunk(GenerateChunkKind.Text, pending.ToString());
                        pending.Clear();
                    }
                    yield return chunk;
                    continue;
                }

                pending.Append(chunk.Text);
                string text = pending.ToString();
                int at = -1;
                foreach (string stop in stops)
                {
                    int i = text.IndexOf(stop, StringComparison.Ordinal);
                    if (i >= 0 && (at < 0 || i < at)) at = i;
                }
                if (at >= 0)
                {
                    if (at > 0) yield return chunk with { Text = text[..at] };
                    linked.Cancel();
                    yield break;
                }

                int emit = text.Length - LongestStopPrefixAtEnd(text, stops);
                if (emit > 0)
                {
                    yield return chunk with { Text = text[..emit] };
                    pending.Remove(0, emit);
                }
            }

            if (pending.Length > 0)
                yield return new GenerateChunk(GenerateChunkKind.Text, pending.ToString());
        }
        finally
        {
            try { await enumerator.DisposeAsync(); }
            catch (OperationCanceledException) { /* the generation we just cancelled */ }
        }
    }

    /// <summary>Length of the longest suffix of <paramref name="text"/> that is a proper prefix of some stop string.</summary>
    internal static int LongestStopPrefixAtEnd(string text, IReadOnlyList<string> stops)
    {
        int best = 0;
        foreach (string stop in stops)
        {
            int max = Math.Min(stop.Length - 1, text.Length);
            for (int k = max; k > best; k--)
            {
                if (string.CompareOrdinal(text, text.Length - k, stop, 0, k) == 0) { best = k; break; }
            }
        }
        return best;
    }
}
