using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>One chunk returned for a query, best first.</summary>
public sealed record CollectionHit(string Document, int ChunkIndex, float Score, string Text);

/// <summary>The answer to a query: the hits, and whether a reranker ordered them.</summary>
public sealed record CollectionAnswer(string Collection, bool Reranked, string EmbeddingModel, IReadOnlyList<CollectionHit> Hits);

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
    /// </summary>
    public static async Task<CollectionAnswer?> QueryAsync(
        CollectionStore store, ICollectionEncoders encoders, string name, string query, int topK, int topN, CancellationToken ct)
    {
        CollectionFile? file = await store.ReadAsync(name, ct);
        if (file is null) return null;

        CollectionEncoderIdentity identity = encoders.EmbeddingIdentity
            ?? throw new CollectionEncoderException(CollectionEndpoints.NoEmbeddingMessage);
        CollectionStore.CheckModel(file.Header, identity, file.Header.Dimensions);

        float[] queryVector = (await encoders.EmbedAsync([query], ct))[0];
        if (queryVector.Length != file.Header.Dimensions)
            throw new CollectionConflictException(
                $"The query embeds to {queryVector.Length} dimensions; collection '{name}' has {file.Header.Dimensions}.");

        var nearest = file.Nearest(queryVector, topK);
        bool reranked = encoders.RerankerConfigured && nearest.Count > 0;
        List<CollectionHit> hits;
        if (reranked)
        {
            string[] texts = nearest.Select(n => n.Chunk.Text).ToArray();
            var scored = await encoders.RerankAsync(query, texts, topN, ct);
            hits = scored
                .Select(s => new CollectionHit(nearest[s.Index].Chunk.Document, nearest[s.Index].Chunk.ChunkIndex, s.Score, nearest[s.Index].Chunk.Text))
                .ToList();
        }
        else
        {
            hits = nearest.Take(topN)
                .Select(n => new CollectionHit(n.Chunk.Document, n.Chunk.ChunkIndex, n.Score, n.Chunk.Text))
                .ToList();
        }
        return new CollectionAnswer(name, reranked, identity.ModelFile, hits);
    }
}
