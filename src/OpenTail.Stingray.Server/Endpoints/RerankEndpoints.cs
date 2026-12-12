using OpenTail.Stingray.Core.Embeddings;

namespace OpenTail.Stingray.Server.Endpoints;

public static class RerankEndpoints
{
    public static IEndpointRouteBuilder MapRerankEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/v1/rerank", async (HttpContext ctx) =>
        {
            RerankApiRequest? req;
            try
            {
                req = await JsonSerializer.DeserializeAsync<RerankApiRequest>(ctx.Request.Body, cancellationToken: ctx.RequestAborted);
            }
            catch (JsonException)
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", "Invalid JSON request body"), OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }

            if (req is null || string.IsNullOrWhiteSpace(req.Query))
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", "'query' field is required."), OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }

            if (req.Documents is null || req.Documents.Count == 0)
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", "'documents' list cannot be empty."), OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }

            if (RequestParameterValidation.ValidateRerankTopN(req.TopN) is { } topNError)
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", topNError), OpenTailStingrayJsonContext.Default.ErrorResponse),
                    ctx.RequestAborted);
                return;
            }

            string? modelPath = EncoderModelResolver.Resolve(req.Model, EncoderModelResolver.RerankEnv);
            if (modelPath is null)
            {
                ctx.Response.StatusCode = 404;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(EncoderModelResolver.NotFoundJson(req.Model, EncoderModelResolver.RerankEnv));
                return;
            }

            var engine = Engine.Encoders.EncoderPipelineFactory.GetSharedReranker(modelPath);

            var rerankReq = new RerankRequest
            {
                Query = req.Query,
                Documents = req.Documents,
                TopN = req.TopN,
                Model = modelPath,
                ReturnDocuments = req.ReturnDocuments
            };

            RerankResult result;
            try
            {
                lock (engine) result = engine.Rerank(rerankReq); // the GGUF forward pass is not re-entrant
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                // A checkpoint the factory cannot run (e.g. an XLM-RoBERTa cross-encoder GGUF such as bge-reranker-v2-m3, which
                // falls through to the bi-encoder path) used to end the connection with an empty 500. Name the cause instead.
                ctx.Response.StatusCode = 500;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(new ErrorResponse("internal_error",
                    $"The rerank model '{Path.GetFileName(modelPath)}' could not run ({ex.GetType().Name}: {ex.Message}). Supported rerankers: " +
                    "ModernBERT reranker GGUFs, Hugging Face cross-encoder directories, and GGUF embedding models (cosine)."),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }

            var responseObj = new RerankApiResponse
            {
                Id = $"rerank-{Guid.NewGuid():N}",
                Results = result.Results.Select(r => new RerankItemResponse
                {
                    Index = r.Index,
                    RelevanceScore = r.RelevanceScore,
                    Document = r.Document
                }).ToList(),
                Meta = new RerankMetaResponse
                {
                    Tokens = new RerankTokensMeta
                    {
                        InputTokens = result.TotalTokens,
                        OutputTokens = result.Results.Count
                    }
                }
            };

            ctx.Response.StatusCode = 200;
            ctx.Response.ContentType = "application/json";
            await JsonSerializer.SerializeAsync(ctx.Response.Body, responseObj, cancellationToken: ctx.RequestAborted);
        }).WithOperationMetrics("rerank", "rerank");

        return app;
    }
}

public sealed record RerankApiRequest
{
    [JsonPropertyName("model")]
    public string? Model { get; init; }

    [JsonPropertyName("query")]
    public string? Query { get; init; }

    [JsonPropertyName("documents")]
    public List<string>? Documents { get; init; }

    [JsonPropertyName("top_n")]
    public int? TopN { get; init; }

    [JsonPropertyName("return_documents")]
    public bool ReturnDocuments { get; init; } = true;
}

public sealed record RerankApiResponse
{
    [JsonPropertyName("id")]
    public string Id { get; init; } = string.Empty;

    [JsonPropertyName("results")]
    public List<RerankItemResponse> Results { get; init; } = [];

    [JsonPropertyName("meta")]
    public RerankMetaResponse Meta { get; init; } = new();
}

public sealed record RerankItemResponse
{
    [JsonPropertyName("index")]
    public int Index { get; init; }

    [JsonPropertyName("relevance_score")]
    public float RelevanceScore { get; init; }

    [JsonPropertyName("document")]
    public string? Document { get; init; }
}

public sealed record RerankMetaResponse
{
    [JsonPropertyName("tokens")]
    public RerankTokensMeta Tokens { get; init; } = new();
}

public sealed record RerankTokensMeta
{
    [JsonPropertyName("input_tokens")]
    public int InputTokens { get; init; }

    [JsonPropertyName("output_tokens")]
    public int OutputTokens { get; init; }
}
