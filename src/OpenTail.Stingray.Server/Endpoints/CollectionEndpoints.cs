using System.Text.Json;
using OpenTail.Stingray.Server.Collections;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>One document in <c>POST /v1/collections/{name}/documents</c>.</summary>
public sealed record CollectionDocumentInput(string? Name, string? Text, [property: System.Text.Json.Serialization.JsonPropertyName("data_base64")] string? DataBase64 = null);

/// <summary>
/// Body of <c>POST /v1/collections/{name}/documents</c>. <c>ChunkChars</c> is the size of the pieces the documents are cut into, an eighth of it shared by neighbours.
/// It is chosen with the first documents; later ones are cut as those were.
/// </summary>
public sealed record CollectionAddRequest(CollectionDocumentInput[]? Documents, int? ChunkChars = null);

/// <summary>Response of <c>POST /v1/collections/{name}/documents</c>.</summary>
public sealed record CollectionAddResponse(
    string Name, int DocumentsAdded, int ChunksAdded, int Chunks, int Dimensions, string EmbeddingModel);

/// <summary>Body of <c>POST /v1/collections/{name}/query</c>. <c>TopK</c> chunks are reranked; <c>TopN</c> are returned.</summary>
public sealed record CollectionQueryRequest(string? Query, int? TopK, int? TopN, int? LexicalPool = null);

/// <summary>One chunk in a query answer. <c>Score</c> is the reranker's relevance score, or the cosine similarity without one.</summary>
public sealed record CollectionQueryResult(string Document, int ChunkIndex, float Score, string Text);

/// <summary>Response of <c>POST /v1/collections/{name}/query</c>. <c>Reranked</c> is false when no reranker is configured.</summary>
public sealed record CollectionQueryResponse(
    string Collection, bool Reranked, string EmbeddingModel, CollectionQueryResult[] Results);

/// <summary>
/// One collection. <c>DocumentNames</c> is set on the single-collection route and null in the listing. <c>Error</c> is set in
/// the listing when the file is damaged; its other fields are then empty.
/// </summary>
public sealed record CollectionSummaryResponse(
    string Name,
    DateTime CreatedUtc,
    int Documents,
    int Chunks,
    string EmbeddingModel,
    int Dimensions,
    int ChunkChars,
    int OverlapChars,
    string[]? DocumentNames = null,
    string? Error = null);

/// <summary>Response of <c>GET /v1/collections</c>.</summary>
public sealed record CollectionListResponse(CollectionSummaryResponse[] Data);

/// <summary>Response of <c>DELETE /v1/collections/{name}</c>.</summary>
public sealed record CollectionDeleteResponse(string Name, bool Deleted);

/// <summary>Response of <c>DELETE /v1/collections/{name}/documents/{document}</c>.</summary>
public sealed record CollectionDocumentDeleteResponse(string Collection, string Document, bool Deleted);

/// <summary>
/// Document collections (features plan 5.2): a folder of documents, each cut into chunks and embedded, searched by a query
/// and reranked.
/// <list type="bullet">
/// <item><c>POST /v1/collections/{name}/documents</c> chunks and embeds the documents and stores them; the collection is created on first use.</item>
/// <item><c>POST /v1/collections/{name}/query</c> embeds the query, takes the nearest chunks, and returns the best after reranking.</item>
/// <item><c>GET /v1/collections</c> and <c>GET /v1/collections/{name}</c> list the collections; the single route names the documents.</item>
/// <item><c>DELETE /v1/collections/{name}</c> and <c>DELETE /v1/collections/{name}/documents/{document}</c> remove a collection or one document.</item>
/// </list>
/// The embedding and reranking models are the server's <c>STINGRAY_EMBEDDING_MODEL</c> and <c>STINGRAY_RERANK_MODEL</c>.
/// </summary>
public static class CollectionEndpoints
{
    internal const int MaxDocumentsPerRequest = 100;
    internal const int MaxChunksPerRequest = 2000;
    internal const int EmbedBatchSize = 32;
    internal const int MinChunkChars = 200;
    internal const int MaxChunkChars = 8000;
    internal const int DefaultTopK = 50; // the candidate pool the reranker sees; 20 missed a relevant file on 1 of 10 live questions (2026-12-17)
    internal const int MaxTopK = 200;
    internal const int DefaultTopN = 5;
    internal const int MaxTopN = 50;
    // Chunks added by keyword match when a reranker is configured (features plan 5.4). On by default: 20 fixed the one chunk-level miss
    // measured (Q7) and changed no other answer in 20 questions, at about 3 s more per query. lexical_pool 0 turns it off.
    internal const int DefaultLexicalPool = 20;
    internal const int MaxLexicalPool = 50;

    internal const string NameMessage =
        "name must be 1 to 64 characters: a letter or digit, then letters, digits, '.', '_' or '-'.";

    internal const string DocumentNameMessage =
        "each document needs a name of 1 to 256 characters with no control characters.";

    internal const string NoDirectoryMessage =
        "Collections need a folder: set STINGRAY_COLLECTIONS_DIR, or STINGRAY_MODEL so _collections can sit beside the model.";

    internal const string InvalidRequest = "invalid_request_error";
    internal const string NotFound = "not_found_error";
    internal const string Conflict = "conflict_error";
    internal const string NotImplemented = "not_implemented";
    internal const string ServerError = "server_error";

    public static IEndpointRouteBuilder MapCollectionEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapGet("/v1/collections", HandleList);
        app.MapGet("/v1/collections/{name}", HandleGet);
        app.MapDelete("/v1/collections/{name}", HandleDelete);
        app.MapPost("/v1/collections/{name}/documents", HandleAddDocuments);
        app.MapDelete("/v1/collections/{name}/documents/{*document}", HandleDeleteDocument);
        app.MapPost("/v1/collections/{name}/query", HandleQuery);
        return app;
    }

    private static async Task HandleList(HttpContext ctx, CollectionStore store)
    {
        try
        {
            IReadOnlyList<CollectionSummary> list = await store.ListAsync(ctx.RequestAborted);
            var data = list.Select(s => s.Header is { } header
                ? Summary(header, s.Documents, s.Chunks, null)
                : new CollectionSummaryResponse(s.Name, default, 0, 0, "", 0, 0, 0, Error: s.Error)).ToArray();
            await WriteJsonAsync(ctx, 200, new CollectionListResponse(data), OpenTailStingrayJsonContext.Default.CollectionListResponse);
        }
        catch (InvalidOperationException) { await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, ServerError, ex.Message); }
    }

    private static async Task HandleGet(HttpContext ctx, string name, CollectionStore store)
    {
        if (!CollectionStore.IsValidName(name)) { await WriteErrorAsync(ctx, 400, InvalidRequest, NameMessage); return; }
        try
        {
            CollectionFile? file = await store.ReadAsync(name, ctx.RequestAborted);
            if (file is null) { await WriteErrorAsync(ctx, 404, NotFound, $"There is no collection named '{name}'."); return; }
            await WriteJsonAsync(ctx, 200, Summary(file.Header, file.Documents.Count, file.Chunks.Count, file.Documents.ToArray()),
                OpenTailStingrayJsonContext.Default.CollectionSummaryResponse);
        }
        catch (InvalidOperationException) { await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, ServerError, ex.Message); }
    }

    private static async Task HandleDelete(HttpContext ctx, string name, CollectionStore store)
    {
        if (!CollectionStore.IsValidName(name)) { await WriteErrorAsync(ctx, 400, InvalidRequest, NameMessage); return; }
        try
        {
            bool deleted = await store.DeleteAsync(name, ctx.RequestAborted);
            if (!deleted) { await WriteErrorAsync(ctx, 404, NotFound, $"There is no collection named '{name}'."); return; }
            await WriteJsonAsync(ctx, 200, new CollectionDeleteResponse(name, true), OpenTailStingrayJsonContext.Default.CollectionDeleteResponse);
        }
        catch (InvalidOperationException) { await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage); }
    }

    private static async Task HandleDeleteDocument(HttpContext ctx, string name, string document, CollectionStore store)
    {
        if (!CollectionStore.IsValidName(name)) { await WriteErrorAsync(ctx, 400, InvalidRequest, NameMessage); return; }
        if (!CollectionStore.IsValidDocumentName(document)) { await WriteErrorAsync(ctx, 400, InvalidRequest, DocumentNameMessage); return; }
        try
        {
            (bool collectionFound, bool documentFound) = await store.DeleteDocumentAsync(name, document, ctx.RequestAborted);
            if (!collectionFound) { await WriteErrorAsync(ctx, 404, NotFound, $"There is no collection named '{name}'."); return; }
            if (!documentFound) { await WriteErrorAsync(ctx, 404, NotFound, $"Collection '{name}' has no document named '{document}'."); return; }
            await WriteJsonAsync(ctx, 200, new CollectionDocumentDeleteResponse(name, document, true),
                OpenTailStingrayJsonContext.Default.CollectionDocumentDeleteResponse);
        }
        catch (InvalidOperationException) { await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, ServerError, ex.Message); }
    }

    private static async Task HandleAddDocuments(HttpContext ctx, string name, CollectionStore store, ICollectionEncoders encoders)
    {
        if (!CollectionStore.IsValidName(name)) { await WriteErrorAsync(ctx, 400, InvalidRequest, NameMessage); return; }

        CollectionAddRequest? req;
        try
        {
            req = await JsonSerializer.DeserializeAsync(ctx.Request.Body, OpenTailStingrayJsonContext.Default.CollectionAddRequest, ctx.RequestAborted);
        }
        catch (JsonException ex)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, "The body is not valid JSON: " + ex.Message);
            return;
        }
        if (req?.Documents is not { Length: > 0 } docs)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, "documents must be a non-empty array of {name, text} objects.");
            return;
        }
        if (docs.Length > MaxDocumentsPerRequest)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, $"A request holds at most {MaxDocumentsPerRequest} documents; this one has {docs.Length}.");
            return;
        }

        if (req.ChunkChars is < MinChunkChars or > MaxChunkChars)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, $"chunk_chars must be from {MinChunkChars} to {MaxChunkChars}.");
            return;
        }

        CollectionFile? existing;
        try { existing = store.DirectoryPath is null ? null : await store.ReadAsync(name, ctx.RequestAborted); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, ServerError, ex.Message); return; }
        int usual = encoders.RerankerConfigured ? CollectionChunker.DefaultChunkCharsForReranker : CollectionChunker.DefaultChunkChars;
        var (chunkChars, overlapChars) = (req.ChunkChars, existing?.Header) switch
        {
            (null, { } header) => (header.ChunkChars, header.OverlapChars),
            var (chosen, _) => (chosen ?? usual, CollectionChunker.OverlapFor(chosen ?? usual)),
        };

        try
        {
            docs = docs.SelectMany(d => CollectionDocumentReader.Expand(d)).Select(d => d!).ToArray();
        }
        catch (Exception ex) when (ex is InvalidDataException or FormatException or NotSupportedException)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, ex.Message);
            return;
        }

        // Chunk and check every document before any embedding runs.
        var names = new HashSet<string>(StringComparer.Ordinal);
        var plans = new List<(string Name, List<string> Texts)>(docs.Length);
        foreach (CollectionDocumentInput? d in docs)
        {
            if (d is null || !CollectionStore.IsValidDocumentName(d.Name)) { await WriteErrorAsync(ctx, 400, InvalidRequest, DocumentNameMessage); return; }
            if (string.IsNullOrWhiteSpace(d.Text)) { await WriteErrorAsync(ctx, 400, InvalidRequest, $"document '{d.Name}' has no text."); return; }
            if (!names.Add(d.Name!)) { await WriteErrorAsync(ctx, 400, InvalidRequest, $"document '{d.Name}' appears twice in one request."); return; }
            plans.Add((d.Name!, CollectionChunker.Split(d.Text!, chunkChars, overlapChars).ToList()));
        }
        int totalChunks = plans.Sum(p => p.Texts.Count);
        if (totalChunks == 0)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, "the documents hold no text once chunked.");
            return;
        }
        if (totalChunks > MaxChunksPerRequest)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest,
                $"This request makes {totalChunks} chunks; the limit is {MaxChunksPerRequest}. Send fewer or smaller documents.");
            return;
        }

        if (store.DirectoryPath is null) { await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage); return; }
        CollectionEncoderIdentity? identity = encoders.EmbeddingIdentity;
        if (identity is null) { await WriteErrorAsync(ctx, 501, NotImplemented, NoEmbeddingMessage); return; }

        // A collection that exists must be searched with the same model and hold pieces of one size: refuse before spending any embedding time on it.
        if (existing is not null)
        {
            try
            {
                CollectionStore.CheckModel(existing.Header, identity, existing.Header.Dimensions);
                CollectionStore.CheckChunking(existing.Header, chunkChars, overlapChars);
            }
            catch (CollectionConflictException ex) { await WriteErrorAsync(ctx, 409, Conflict, ex.Message); return; }
        }

        float[][] vectors;
        try
        {
            vectors = await EmbedAllAsync(encoders, plans.SelectMany(p => p.Texts).ToList(), ctx.RequestAborted);
        }
        catch (CollectionEncoderException ex) { await WriteErrorAsync(ctx, 501, NotImplemented, ex.Message); return; }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested) { return; }

        int dimensions = vectors[0].Length;
        var documents = new List<CollectionDocumentChunks>(plans.Count);
        int offset = 0;
        foreach ((string docName, List<string> texts) in plans)
        {
            documents.Add(new CollectionDocumentChunks(docName, texts, vectors[offset..(offset + texts.Count)]));
            offset += texts.Count;
        }

        var settings = new CollectionHeader(name, DateTime.UtcNow, identity.ModelFile, identity.ModelBytes, dimensions,
            chunkChars, overlapChars);
        try
        {
            CollectionFile file = await store.AddDocumentsAsync(name, settings, documents, ctx.RequestAborted);
            await WriteJsonAsync(ctx, 200,
                new CollectionAddResponse(name, plans.Count, totalChunks, file.Chunks.Count, file.Header.Dimensions, identity.ModelFile),
                OpenTailStingrayJsonContext.Default.CollectionAddResponse);
        }
        catch (CollectionConflictException ex) { await WriteErrorAsync(ctx, 409, Conflict, ex.Message); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, ServerError, ex.Message); }
    }

    private static async Task HandleQuery(HttpContext ctx, string name, CollectionStore store, ICollectionEncoders encoders)
    {
        if (!CollectionStore.IsValidName(name)) { await WriteErrorAsync(ctx, 400, InvalidRequest, NameMessage); return; }

        CollectionQueryRequest? req;
        try
        {
            req = await JsonSerializer.DeserializeAsync(ctx.Request.Body, OpenTailStingrayJsonContext.Default.CollectionQueryRequest, ctx.RequestAborted);
        }
        catch (JsonException ex)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, "The body is not valid JSON: " + ex.Message);
            return;
        }
        if (string.IsNullOrWhiteSpace(req?.Query)) { await WriteErrorAsync(ctx, 400, InvalidRequest, "query must be a non-empty string."); return; }
        int topK = req.TopK ?? DefaultTopK;
        int topN = req.TopN ?? DefaultTopN;
        if (topK is < 1 or > MaxTopK) { await WriteErrorAsync(ctx, 400, InvalidRequest, $"top_k must be from 1 to {MaxTopK}."); return; }
        if (topN is < 1 or > MaxTopN) { await WriteErrorAsync(ctx, 400, InvalidRequest, $"top_n must be from 1 to {MaxTopN}."); return; }
        int lexicalPool = req.LexicalPool ?? DefaultLexicalPool;
        if (lexicalPool is < 0 or > MaxLexicalPool) { await WriteErrorAsync(ctx, 400, InvalidRequest, $"lexical_pool must be from 0 to {MaxLexicalPool}."); return; }
        string query = req.Query!;

        try
        {
            if (store.DirectoryPath is null) { await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage); return; }
            CollectionAnswer? answer = await CollectionRetrieval.QueryAsync(store, encoders, name, query, topK, topN, ctx.RequestAborted, lexicalPool);
            if (answer is null) { await WriteErrorAsync(ctx, 404, NotFound, $"There is no collection named '{name}'."); return; }

            var results = answer.Hits
                .Select(h => new CollectionQueryResult(h.Document, h.ChunkIndex, h.Score, h.Text))
                .ToArray();
            await WriteJsonAsync(ctx, 200, new CollectionQueryResponse(answer.Collection, answer.Reranked, answer.EmbeddingModel, results),
                OpenTailStingrayJsonContext.Default.CollectionQueryResponse);
        }
        catch (CollectionConflictException ex) { await WriteErrorAsync(ctx, 409, Conflict, ex.Message); }
        catch (CollectionEncoderException ex) { await WriteErrorAsync(ctx, 501, NotImplemented, ex.Message); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, ServerError, ex.Message); }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested) { }
    }

    internal const string NoEmbeddingMessage =
        "Collections need an embedding model: set STINGRAY_EMBEDDING_MODEL to a GGUF file or checkpoint folder.";

    private static async Task<float[][]> EmbedAllAsync(ICollectionEncoders encoders, IReadOnlyList<string> texts, CancellationToken ct)
    {
        var all = new List<float[]>(texts.Count);
        for (int i = 0; i < texts.Count; i += EmbedBatchSize)
        {
            string[] batch = texts.Skip(i).Take(EmbedBatchSize).ToArray();
            float[][] got = await encoders.EmbedAsync(batch, ct);
            if (got.Length != batch.Length)
                throw new InvalidOperationException($"The embedder returned {got.Length} vectors for {batch.Length} texts.");
            all.AddRange(got);
        }
        return all.ToArray();
    }

    private static CollectionSummaryResponse Summary(CollectionHeader h, int documents, int chunks, string[]? names) =>
        new(h.Name, h.CreatedUtc, documents, chunks, h.EmbeddingModelFile, h.Dimensions, h.ChunkChars, h.OverlapChars, names);

    private static Task WriteErrorAsync(HttpContext ctx, int status, string type, string message) =>
        WriteJsonAsync(ctx, status, new ErrorResponse(type, message), OpenTailStingrayJsonContext.Default.ErrorResponse);

    private static async Task WriteJsonAsync<T>(HttpContext ctx, int status, T value, System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(JsonSerializer.Serialize(value, typeInfo), ctx.RequestAborted);
    }
}
