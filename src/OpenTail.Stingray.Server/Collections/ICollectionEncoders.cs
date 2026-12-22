using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>The embedding model a collection was built with: its file name and size. A query with another model is refused.</summary>
public sealed record CollectionEncoderIdentity(string ModelFile, long ModelBytes);

/// <summary>An encoder that is not configured or cannot run. The endpoints answer 501 and name the setting.</summary>
public sealed class CollectionEncoderException(string message) : Exception(message);

/// <summary>
/// The embedding and reranking that collections use (features plan 5.2). The server's defaults serve them:
/// <c>STINGRAY_EMBEDDING_MODEL</c> and <c>STINGRAY_RERANK_MODEL</c>, the same settings <c>/v1/embeddings</c> and
/// <c>/v1/rerank</c> use. Tests substitute a fake.
/// </summary>
public interface ICollectionEncoders
{
    /// <summary>The embedding model in use, or null when none is configured.</summary>
    CollectionEncoderIdentity? EmbeddingIdentity { get; }

    /// <summary>True when a reranker is configured. Without one, queries rank by cosine similarity only.</summary>
    bool RerankerConfigured { get; }

    /// <summary>Embeds each text into one unit-length vector, in input order.</summary>
    Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, CancellationToken ct);

    /// <summary>Embeds a question. Some models read questions differently from documents; the others get the text as it is.</summary>
    async Task<float[]> EmbedQueryAsync(string query, CancellationToken ct) =>
        (await EmbedAsync([QueryText(EmbeddingIdentity?.ModelFile, query)], ct))[0];

    /// <summary>
    /// Qwen3-Embedding expects an instruction before a question and none before a document. On 40 questions over this repository's documents the
    /// right passage came first 26 times with it and 19 without (2026-12-22). The model is known by its file or folder name.
    /// </summary>
    internal static string QueryText(string? modelFile, string query) =>
        modelFile?.Contains("qwen3-embedding", StringComparison.OrdinalIgnoreCase) == true
            ? "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:" + query
            : query;

    /// <summary>Scores the documents against the query and returns the best <paramref name="topN"/> as (index, score), best first.</summary>
    Task<IReadOnlyList<(int Index, float Score)>> RerankAsync(string query, IReadOnlyList<string> documents, int topN, CancellationToken ct);
}

/// <summary>The default encoders: the resident embedding and reranking models named by the server's environment.</summary>
public sealed class ResidentCollectionEncoders : ICollectionEncoders
{
    public CollectionEncoderIdentity? EmbeddingIdentity
    {
        get
        {
            string? path = EmbeddingPath();
            if (path is null) return null;
            return File.Exists(path)
                ? new CollectionEncoderIdentity(Path.GetFileName(path), new FileInfo(path).Length)
                : new CollectionEncoderIdentity(Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar, '/')), 0);
        }
    }

    public bool RerankerConfigured => RerankPath() is not null;

    public Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, CancellationToken ct)
    {
        string path = EmbeddingPath()
            ?? throw new CollectionEncoderException(
                $"Collections need an embedding model: set {EncoderModelResolver.EmbeddingEnv} to a GGUF file or checkpoint folder.");
        return EmbedWith(path, texts, ct);
    }

    public Task<IReadOnlyList<(int Index, float Score)>> RerankAsync(string query, IReadOnlyList<string> documents, int topN, CancellationToken ct)
    {
        string path = RerankPath()
            ?? throw new CollectionEncoderException(
                $"Reranking needs a reranker: set {EncoderModelResolver.RerankEnv} to a reranker checkpoint or GGUF file.");
        return Task.Run<IReadOnlyList<(int Index, float Score)>>(() =>
        {
            ct.ThrowIfCancellationRequested();
            var engine = EncoderPipelineFactory.GetSharedReranker(path);
            RerankResult result;
            lock (engine) // the GGUF forward pass is not re-entrant
                result = engine.Rerank(new RerankRequest { Query = query, Documents = documents, TopN = topN, Model = path, ReturnDocuments = false });
            return result.Results.Select(r => (r.Index, r.RelevanceScore)).ToArray();
        }, ct);
    }

    private static async Task<float[][]> EmbedWith(string path, IReadOnlyList<string> texts, CancellationToken ct)
    {
        ResidentEmbedder embedder = EncoderPipelineFactory.GetResidentEmbedding(path);
        EmbeddingResult result = await embedder.EmbedAsync(
            new EmbeddingRequest { Inputs = texts, Model = path, Normalize = true }, ct);
        return result.Data.OrderBy(d => d.Index).Select(d => d.Vector).ToArray();
    }

    private static string? EmbeddingPath() => EncoderModelResolver.Resolve(null, EncoderModelResolver.EmbeddingEnv);

    private static string? RerankPath() => EncoderModelResolver.Resolve(null, EncoderModelResolver.RerankEnv);
}
