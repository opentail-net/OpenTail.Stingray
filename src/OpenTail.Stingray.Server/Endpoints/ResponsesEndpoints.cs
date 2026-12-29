
using OpenTail.Stingray.Server.SavedCaches;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// OpenAI Responses API: POST /v1/responses
/// Supports both streaming (SSE) and non-streaming responses.
/// Input can be a plain string or an array of message objects.
/// </summary>
public static class ResponsesEndpoints
{
    public static IEndpointRouteBuilder MapResponsesEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/v1/responses", HandleCreateResponse).WithConcurrencyLimit();
        return app;
    }

    private static async Task HandleCreateResponse(
        HttpContext ctx,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        var opts = options.Value;
        // A saved document cache still loading is not in the engine yet (see the chat route): wait for the startup load, bounded.
        await ctx.RequestServices.GetRequiredService<SavedCacheStore>().WaitForAutoLoadAsync(OpenAiEndpoints.CacheAutoLoadWait, ctx.RequestAborted);
        ResponsesRequest? req;
        try
        {
            req = await JsonRequestReader.ReadAsync(ctx, OpenTailStingrayJsonContext.Default.ResponsesRequest);
        }
        catch (JsonException ex) when (ex.Message == JsonRequestReader.NotUtf8Message)
        {
            await WriteBadRequestAsync(ctx, JsonRequestReader.NotUtf8Message);
            return;
        }
        catch
        {
            await WriteBadRequestAsync(ctx, "The request body is not valid JSON.");
            return;
        }

        if (req is null)
        {
            await WriteBadRequestAsync(ctx, "The request body must be a JSON object.");
            return;
        }
        if (RequestParameterValidation.ValidateResponses(req) is { } invalid)
        {
            await WriteBadRequestAsync(ctx, invalid);
            return;
        }
        if (ValidateInput(req.Input) is { } inputError)
        {
            await WriteBadRequestAsync(ctx, inputError);
            return;
        }

        // docs/032 Phase 7: resolve + acquire the requested model — but ONLY in multi-model mode.
        // Single-model mode keeps resolving IInferenceEngine/ChatTemplateRenderer directly from DI,
        // exactly as before Phase 7 existed — see OpenAiEndpoints.HandleChatCompletion's identical
        // branch for why.
        IInferenceEngine engine;
        ChatTemplateRenderer chatTemplate;
        ModelRuntimeHandle? handle = null;
        if (inferenceService.IsMultiModel)
        {
            ModelId resolvedModelId;
            try
            {
                resolvedModelId = inferenceService.ResolveModel(req.Model);
            }
            catch (ModelNotFoundException ex)
            {
                await WriteErrorResponseAsync(ctx, 404, "invalid_request_error", ex.Message);
                return;
            }

            try
            {
                handle = await inferenceService.AcquireAsync(resolvedModelId, ctx.RequestAborted);
            }
            catch (InsufficientResourcesException ex)
            {
                await WriteErrorResponseAsync(ctx, 503, "insufficient_resources", ex.Message);
                return;
            }
            catch (NotSupportedException ex)
            {
                ctx.Response.StatusCode = ModelLoadRefusal.StatusCode;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse(ModelLoadRefusal.ErrorType, ex.Message),
                        OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }

            engine = handle.Runtime.Loaded.Engine;
            chatTemplate = new ChatTemplateRenderer(handle.Runtime.Loaded.Architecture, handle.Runtime.Loaded.ChatTemplate);
            chatTemplate.Configure(handle.Runtime.Loaded.Architecture, handle.Runtime.Loaded.ChatTemplate,
                handle.Runtime.Loaded.ToolBoundaryStopTokenIds, handle.Runtime.Loaded.Grammar);
        }
        else
        {
            engine = ctx.RequestServices.GetRequiredService<IInferenceEngine>();
            chatTemplate = ctx.RequestServices.GetRequiredService<ChatTemplateRenderer>();
        }
        using var handleGuard = handle;

        metrics.RecordRequest();

        // Tools, or a conversation that already holds function calls: the chat-completions rendering and tool-call parsing.
        if (HasTools(req) || HasFunctionItems(req.Input))
        {
            if (ResponsesStructuredOutput.Requested(req))
            {
                await WriteBadRequestAsync(ctx, "text.format json_schema cannot be combined with tools yet; send the schema without tools.");
                return;
            }
            await ResponsesTools.HandleAsync(ctx, req, engine, chatTemplate, opts, metrics);
            return;
        }

        var messages = BuildMessageList(req);
        // Apply the same model-family thinking default as the chat endpoints: Gemma 4 defaults
        // reasoning off (ChatTemplateRenderer.ModelDefaultsThinkingOff), and STINGRAY_NO_THINKING
        // forces it off globally. /v1/responses has no per-request thinking flag, so the family
        // default + the server kill-switch are the whole decision.
        // A text.format json_schema holds the output from its first token, so thinking is off for it (features plan 7.1:
        // thinking on gave no output at all, measured 2026-12-17). /v1/responses has no per-request flag to refuse.
        string? schemaEffort = req.Reasoning is { ValueKind: JsonValueKind.Object } reasoning
            && reasoning.TryGetProperty("effort", out var effort) && effort.ValueKind == JsonValueKind.String
            ? effort.GetString() : null;
        bool schemaThinking = ResponsesStructuredOutput.Requested(req) && schemaEffort is not null
            && schemaEffort is not ("none" or "minimal" or "off");
        bool enableThinking = !opts.DisableThinking && (schemaThinking ||
            (!chatTemplate.ModelDefaultsThinkingOff && !ResponsesStructuredOutput.Requested(req)));
        string prompt;
        try
        {
            prompt = chatTemplate.Format(messages, enableThinking);
        }
        catch (ChatTemplateException)
        {
            // The template rejected the message list (e.g. non-alternating roles) — bad input, not a server fault.
            await WriteBadRequestAsync(ctx, "The chat template rejected the message list (for example roles that do not alternate).");
            return;
        }

        var sp = SamplingParamsBuilder.Build(opts,
            temperature: req.Temperature,
            topP:        req.TopP,
            maxTokens:   req.MaxOutputTokens,
            thinkingDisabled: !enableThinking,
            keepAnswerRoom: chatTemplate.ThinkingLeavesAnswerRoom);

        var (schemaOk, schemaConstraint) = await ResponsesStructuredOutput.TryBuildAsync(ctx, req, chatTemplate);
        if (!schemaOk) return;
        if (schemaConstraint is not null)
        {
            if (schemaThinking && enableThinking)
            {
                schemaConstraint = chatTemplate.AfterReasoning(prompt, schemaConstraint);
                if (schemaConstraint is null)
                {
                    await WriteBadRequestAsync(ctx, "This chat template cannot open a reasoning block before json_schema output.");
                    return;
                }
            }
            sp = sp with { Constraint = schemaConstraint };
        }

        var responseId = $"resp_{Guid.NewGuid():N}";
        var itemId = $"msg_{Guid.NewGuid():N}";
        long createdAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        string modelId = engine.ModelId;
        using var timing = metrics.BeginServingRequest("openai.responses", engine.ModelId, ctx.RequestAborted);

        if (req.Stream == true)
        {
            // A28: refuse an over-long prompt before the SSE headers are set (they are committed by the first write below).
            try { engine.CheckPromptFitsContext(prompt); }
            catch (ContextLimitExceededException ex)
            {
                await WriteContextLimitAsync(ctx, ex);
                return;
            }

            ctx.Response.ContentType = "text/event-stream";
            ctx.Response.Headers.CacheControl = "no-cache";
            ctx.Response.Headers.Connection = "keep-alive";

            // response.created
            var createdEvent = new RespCreatedEvent("response.created",
                new RespObject(responseId, "response", createdAt, modelId, "in_progress",
                    [], new RespUsage(0, 0, 0)));
            await WriteEvent(ctx.Response, "response.created",
                JsonSerializer.Serialize(createdEvent, OpenTailStingrayJsonContext.Default.RespCreatedEvent));

            // response.output_item.added
            var itemAddedEvent = new RespOutputItemAddedEvent("response.output_item.added", 0,
                new RespOutputItem(itemId, "message", "assistant", []));
            await WriteEvent(ctx.Response, "response.output_item.added",
                JsonSerializer.Serialize(itemAddedEvent, OpenTailStingrayJsonContext.Default.RespOutputItemAddedEvent));

            // response.content_part.added
            var partAddedEvent = new RespContentPartAddedEvent("response.content_part.added",
                itemId, 0, 0, new RespContentPart("output_text", ""));
            await WriteEvent(ctx.Response, "response.content_part.added",
                JsonSerializer.Serialize(partAddedEvent, OpenTailStingrayJsonContext.Default.RespContentPartAddedEvent));

            var sb = new StringBuilder();
            long tokenCount = 0;
            int promptTokens = 0;
            try
            {
                await foreach (var chunk in engine.GenerateChunksAsync(prompt, sp, ctx.RequestAborted))
                {
                    // The engine reports the prompt size out of band, as a usage chunk; only text chunks are the answer.
                    if (chunk.Kind == GenerateChunkKind.Usage) { promptTokens = chunk.PromptTokens; continue; }
                    if (chunk.Kind != GenerateChunkKind.Text) continue;
                    string token = chunk.Text;
                    timing.MarkAdmitted();
                    timing.MarkFirstToken();
                    tokenCount++;
                    sb.Append(token);
                    var deltaEvent = new RespOutputTextDeltaEvent("response.output_text.delta",
                        itemId, 0, 0, token);
                    await WriteEvent(ctx.Response, "response.output_text.delta",
                        JsonSerializer.Serialize(deltaEvent, OpenTailStingrayJsonContext.Default.RespOutputTextDeltaEvent));
                }
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                GenerationFailure.LogStreamed(ctx, ex);
                var failed = new RespObject(responseId, "response", createdAt, modelId, "failed",
                    [new RespOutputItem(itemId, "message", "assistant", [new RespContentPart("output_text", sb.ToString())], Status: "incomplete")],
                    new RespUsage(promptTokens, (int)tokenCount, promptTokens + (int)tokenCount),
                    Error: new RespError(GenerationFailure.Describe(ex).Type, ex.Message));
                await WriteEvent(ctx.Response, "response.failed", JsonSerializer.Serialize(
                    new RespCompletedEvent("response.failed", failed), OpenTailStingrayJsonContext.Default.RespCompletedEvent));
                await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
                return;
            }

            string fullText = sb.ToString();

            // response.output_text.done
            var textDoneEvent = new RespOutputTextDoneEvent("response.output_text.done",
                itemId, 0, 0, fullText);
            await WriteEvent(ctx.Response, "response.output_text.done",
                JsonSerializer.Serialize(textDoneEvent, OpenTailStingrayJsonContext.Default.RespOutputTextDoneEvent));

            // response.output_item.done
            var finalItem = new RespOutputItem(itemId, "message", "assistant",
                [new RespContentPart("output_text", fullText)]);
            var itemDoneEvent = new RespOutputItemDoneEvent("response.output_item.done", 0, finalItem);
            await WriteEvent(ctx.Response, "response.output_item.done",
                JsonSerializer.Serialize(itemDoneEvent, OpenTailStingrayJsonContext.Default.RespOutputItemDoneEvent));

            // response.completed
            var usage = new RespUsage(promptTokens, (int)tokenCount, promptTokens + (int)tokenCount);
            var completedResp = new RespObject(responseId, "response", createdAt, modelId, "completed",
                [finalItem], usage);
            var completedEvent = new RespCompletedEvent("response.completed", completedResp);
            await WriteEvent(ctx.Response, "response.completed",
                JsonSerializer.Serialize(completedEvent, OpenTailStingrayJsonContext.Default.RespCompletedEvent));

            timing.MarkGenerationComplete();
            await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
            timing.SetOutputTokens(tokenCount);
            metrics.RecordTokens(tokenCount);
        }
        else
        {
            var sb = new StringBuilder();
            long tokenCount = 0;
            int promptTokens = 0;
            try
            {
                await foreach (var chunk in engine.GenerateChunksAsync(prompt, sp, ctx.RequestAborted))
                {
                    if (chunk.Kind == GenerateChunkKind.Usage) { promptTokens = chunk.PromptTokens; continue; }
                    if (chunk.Kind != GenerateChunkKind.Text) continue;
                    timing.MarkAdmitted();
                    timing.MarkFirstToken();
                    tokenCount++;
                    sb.Append(chunk.Text);
                }
            }
            catch (ContextLimitExceededException ex)
            {
                await WriteContextLimitAsync(ctx, ex);
                return;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                await GenerationFailure.WriteAsync(ctx, ex);
                return;
            }

            string text = sb.ToString();
            var usage = new RespUsage(promptTokens, (int)tokenCount, promptTokens + (int)tokenCount);
            var item = new RespOutputItem(itemId, "message", "assistant",
                [new RespContentPart("output_text", text)]);
            timing.MarkGenerationComplete();
            var response = new RespObject(responseId, "response", createdAt, modelId, "completed",
                [item], usage, req.OpentailTiming == true
                    ? OpenTailResponseTiming.From(timing)
                    : null);

            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(response, OpenTailStingrayJsonContext.Default.RespObject),
                ctx.RequestAborted);

            timing.SetOutputTokens(tokenCount);
            metrics.RecordTokens(tokenCount);
        }
    }

    private static bool HasTools(ResponsesRequest req) =>
        req.Tools is { ValueKind: JsonValueKind.Array } t && t.GetArrayLength() > 0;

    private static bool HasFunctionItems(JsonElement? input)
    {
        if (input is not { ValueKind: JsonValueKind.Array } items) return false;
        foreach (var item in items.EnumerateArray())
            if (item.ValueKind == JsonValueKind.Object && item.TryGetProperty("type", out var t)
                && t.GetString() is "function_call" or "function_call_output")
                return true;
        return false;
    }

    private static List<(string role, string content)> BuildMessageList(ResponsesRequest req)
    {
        var list = new List<(string, string)>();

        // instructions → system message
        if (!string.IsNullOrEmpty(req.Instructions))
            list.Add(("system", req.Instructions));

        if (req.Input.HasValue)
        {
            var input = req.Input.Value;
            if (input.ValueKind == JsonValueKind.String)
            {
                list.Add(("user", input.GetString() ?? ""));
            }
            else if (input.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in input.EnumerateArray())
                {
                    string role = "user";
                    string content = "";
                    if (item.TryGetProperty("role", out var roleProp))
                        role = roleProp.GetString() ?? "user";
                    if (item.TryGetProperty("content", out var contentProp))
                    {
                        if (contentProp.ValueKind == JsonValueKind.String)
                            content = contentProp.GetString() ?? "";
                        else if (contentProp.ValueKind == JsonValueKind.Array)
                        {
                            // content is array of {type, text} parts — concatenate text parts
                            var sb = new StringBuilder();
                            foreach (var part in contentProp.EnumerateArray())
                                if (part.TryGetProperty("text", out var textProp))
                                    sb.Append(textProp.GetString());
                            content = sb.ToString();
                        }
                    }
                    if (role == "assistant")
                        content = ChatTemplate.ScrubAssistantThinking(content);
                    list.Add((role, content));
                }
            }
        }

        if (list.Count == 0)
            list.Add(("user", ""));

        return list;
    }

    /// <summary>A 400 with the same error body the chat endpoints send (the flat type and message fields plus the nested error object), so a client can read why.</summary>
    internal static Task WriteBadRequestAsync(HttpContext ctx, string message)
        => WriteErrorResponseAsync(ctx, 400, "invalid_request_error", message);

    private static async Task WriteErrorResponseAsync(HttpContext ctx, int status, string type, string message, string? code = null)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse(type, message, code), OpenTailStingrayJsonContext.Default.ErrorResponse),
            ctx.RequestAborted);
    }

    /// <summary>A28: a prompt past the context window, as a 400 with OpenAI's <c>context_length_exceeded</c> code.</summary>
    internal static Task WriteContextLimitAsync(HttpContext ctx, ContextLimitExceededException ex)
        => WriteErrorResponseAsync(ctx, ContextLimitRefusal.StatusCode, ContextLimitRefusal.ErrorType, ContextLimitRefusal.Message(ex), ContextLimitRefusal.ErrorCode);

    /// <summary>
    /// Checks the shape of <c>input</c> before any message is built. Returns null when it is usable, otherwise a message naming the
    /// field. A JSON null on <c>role</c>, <c>content</c> or <c>text</c> counts as absent, as it did before.
    /// </summary>
    internal static string? ValidateInput(JsonElement? input)
    {
        if (input is not { } value) return "input is required";
        switch (value.ValueKind)
        {
            case JsonValueKind.String:
                return null;
            case JsonValueKind.Array:
            {
                if (value.GetArrayLength() == 0) return "input must not be an empty array";
                int i = 0;
                foreach (var item in value.EnumerateArray())
                {
                    string where = $"input[{i}]";
                    if (item.ValueKind != JsonValueKind.Object) return $"{where} must be an object";
                    if (item.TryGetProperty("role", out var role) && role.ValueKind is not (JsonValueKind.String or JsonValueKind.Null))
                        return $"{where}.role must be a string";
                    if (item.TryGetProperty("content", out var content))
                    {
                        if (content.ValueKind is JsonValueKind.String or JsonValueKind.Null) { }
                        else if (content.ValueKind == JsonValueKind.Array)
                        {
                            int j = 0;
                            foreach (var part in content.EnumerateArray())
                            {
                                if (part.ValueKind != JsonValueKind.Object) return $"{where}.content[{j}] must be an object";
                                if (part.TryGetProperty("text", out var text) && text.ValueKind is not (JsonValueKind.String or JsonValueKind.Null))
                                    return $"{where}.content[{j}].text must be a string";
                                j++;
                            }
                        }
                        else return $"{where}.content must be a string or an array";
                    }
                    i++;
                }
                return null;
            }
            default:
                return "input must be a string or an array";
        }
    }

    internal static async Task WriteEvent(HttpResponse response, string eventType, string data)
    {
        await response.WriteAsync($"event: {eventType}\ndata: {data}\n\n",
            response.HttpContext.RequestAborted);
        await response.Body.FlushAsync(response.HttpContext.RequestAborted);
    }
}

// ── Request / Response types ──────────────────────────────────────────────────

public sealed record ResponsesRequest(
    string? Model,
    JsonElement? Input,
    string? Instructions,
    int? MaxOutputTokens,
    float? Temperature,
    float? TopP,
    bool? Stream,
    [property: System.Text.Json.Serialization.JsonPropertyName("opentail_timing")] bool? OpentailTiming = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("tools")] JsonElement? Tools = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("previous_response_id")] string? PreviousResponseId = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("tool_choice")] JsonElement? ToolChoice = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("reasoning")] JsonElement? Reasoning = null,
    // OpenAI's text options: text.format {type: "json_schema", name, schema, strict} asks for schema-constrained output (features plan 7.1).
    [property: System.Text.Json.Serialization.JsonPropertyName("text")] JsonElement? Text = null);

public sealed record RespObject(
    string Id,
    string Object,
    long CreatedAt,
    string Model,
    string Status,
    RespOutputItem[] Output,
    RespUsage Usage,
    [property: System.Text.Json.Serialization.JsonPropertyName("opentail_timing")] OpenTailResponseTiming? OpenTailTiming = null,
    [property: System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)] RespError? Error = null);

/// <summary>Why a response has the status <c>failed</c>.</summary>
public sealed record RespError(string Code, string Message);

public sealed record RespOutputItem(
    string Id,
    string Type,
    string? Role,
    RespContentPart[]? Content,
    // function_call items (tool calls): call_id, name, JSON arguments, status
    [property: System.Text.Json.Serialization.JsonPropertyName("call_id")] string? CallId = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("name")] string? Name = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("arguments")] string? Arguments = null,
    [property: System.Text.Json.Serialization.JsonPropertyName("status")] string? Status = null);

public sealed record RespFunctionCallArgumentsDeltaEvent(string Type, string ItemId, int OutputIndex, string Delta);

public sealed record RespFunctionCallArgumentsDoneEvent(string Type, string ItemId, int OutputIndex, string Arguments);

public sealed record RespContentPart(string Type, string Text);

public sealed record RespUsage(int InputTokens, int OutputTokens, int TotalTokens);

// Streaming event types

public sealed record RespCreatedEvent(string Type, RespObject Response);

public sealed record RespOutputItemAddedEvent(string Type, int OutputIndex, RespOutputItem Item);

public sealed record RespContentPartAddedEvent(
    string Type, string ItemId, int OutputIndex, int ContentIndex, RespContentPart Part);

public sealed record RespOutputTextDeltaEvent(
    string Type, string ItemId, int OutputIndex, int ContentIndex, string Delta);

public sealed record RespOutputTextDoneEvent(
    string Type, string ItemId, int OutputIndex, int ContentIndex, string Text);

public sealed record RespOutputItemDoneEvent(string Type, int OutputIndex, RespOutputItem Item);

public sealed record RespCompletedEvent(string Type, RespObject Response);
