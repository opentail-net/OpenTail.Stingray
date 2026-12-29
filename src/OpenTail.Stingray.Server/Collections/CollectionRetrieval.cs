using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>One chunk returned for a query, best first.</summary>
public sealed record CollectionHit(string Document, int ChunkIndex, float Score, string Text);

/// <summary>The answer to a query: the hits, and whether a reranker ordered them.</summary>
public sealed record CollectionAnswer(string Collection, bool Reranked, string EmbeddingModel, IReadOnlyList<CollectionHit> Hits, IReadOnlyList<string>? CopyDocuments = null);

/// <summary>
/// The query that <c>POST /v1/collections/{name}/query</c> and a chat with <c>stingray_collection</c> both run: embed the
/// query, take the nearest chunks by cosine, rerank them when a reranker is configured.
/// </summary>
public static class CollectionRetrieval
{
    /// <summary>
    /// Runs the query. Returns null when no collection has this name. Throws <see cref="CollectionConflictException"/> when the
    /// collection was built with another model or dimensions, <see cref="CollectionEncoderException"/> when no embedding model
    /// is configured, and <see cref="CollectionFormatException"/> when the file is damaged.
    /// <para>
    /// <paramref name="lexicalPool"/> (features plan 5.4) adds up to that many chunks that share a keyword with the query (BM25)
    /// to the reranker's candidates, beside the nearest <paramref name="topK"/>. It applies only when a reranker orders the hits:
    /// without one the answer is the cosine ranking, as before. 0 is off.
    /// </para>
    /// </summary>
    public static async Task<CollectionAnswer?> QueryAsync(
        CollectionStore store, ICollectionEncoders encoders, string name, string query, int topK, int topN, CancellationToken ct,
        int lexicalPool = 0, bool copyDocuments = false)
    {
        CollectionFile? file = await store.ReadAsync(name, ct);
        if (file is null) return null;

        CollectionEncoderIdentity identity = encoders.EmbeddingIdentity
            ?? throw new CollectionEncoderException(CollectionEndpoints.NoEmbeddingMessage);
        CollectionStore.CheckModel(file.Header, identity, file.Header.Dimensions);

        float[] queryVector = await encoders.EmbedQueryAsync(query, ct);
        if (queryVector.Length != file.Header.Dimensions)
            throw new CollectionConflictException(
                $"The query embeds to {queryVector.Length} dimensions; collection '{name}' has {file.Header.Dimensions}.");

        var nearest = file.Nearest(queryVector, topK);
        bool reranked = encoders.RerankerConfigured && nearest.Count > 0;
        List<CollectionHit> hits;
        if (reranked)
        {
            var candidates = nearest.Select(n => n.Chunk).ToList();
            if (lexicalPool > 0)
            {
                var seen = new HashSet<(string Document, int ChunkIndex)>(candidates.Select(c => (c.Document, c.ChunkIndex)));
                foreach (CollectionChunk keyword in KeywordIndex.TopChunks(file.Chunks, query, lexicalPool))
                    if (seen.Add((keyword.Document, keyword.ChunkIndex))) candidates.Add(keyword);
            }
            string[] texts = candidates.Select(c => c.Text).ToArray();
            var scored = await encoders.RerankAsync(query, texts, topN, ct);
            hits = scored
                .Select(s => new CollectionHit(candidates[s.Index].Document, candidates[s.Index].ChunkIndex, s.Score, candidates[s.Index].Text))
                .ToList();
        }
        else
        {
            hits = nearest.Take(topN)
                .Select(n => new CollectionHit(n.Chunk.Document, n.Chunk.ChunkIndex, n.Score, n.Chunk.Text))
                .ToList();
        }
        List<string>? documents = null;
        if (copyDocuments)
        {
            var selected = hits.Select(h => h.Document).Distinct(StringComparer.Ordinal);
            documents = [];
            int remaining = 131072;
            foreach (var chunk in selected.SelectMany(doc => file.Chunks.Where(c => c.Document == doc).OrderBy(c => c.ChunkIndex)))
            {
                if (remaining == 0) break;
                string text = chunk.Text[..Math.Min(chunk.Text.Length, remaining)];
                if (text.Length > 0) documents.Add(text);
                remaining -= text.Length;
            }
        }
        return new CollectionAnswer(name, reranked, identity.ModelFile, hits, documents);
    }
}
