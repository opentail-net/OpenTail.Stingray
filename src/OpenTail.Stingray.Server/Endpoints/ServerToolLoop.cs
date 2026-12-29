using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Server-side tool loop. A chat request that opts in (<c>stingray_tools</c>, or <c>STINGRAY_SERVER_TOOLS</c> when the
/// request does not say) gets the tools of the chosen MCP servers added after its own. Each model turn runs through
/// <see cref="OpenAiEndpoints.ExecuteChatAsync"/>. When every tool call in a turn is a server tool, the server runs them,
/// appends the results and asks the model again. The first turn that asks for anything else (text, a client tool call,
/// or the step limit) is the answer, and it goes back to the client as JSON or as SSE.
/// </summary>
internal static class ServerToolLoop
{
    /// <summary>
    /// Runs the loop for a request that opts in and returns what it decided, writing nothing. <see cref="ServerToolOutcome.NotSelected"/>
    /// when the request selects no server that exists and has tools. Both the OpenAI route and the Anthropic route call it.
    /// </summary>
    public static async Task<ServerToolOutcome> RunAsync(
        HttpContext ctx,
        ChatCompletionRequest req,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        var opts = options.Value;

        // An explicit list (even an empty one) overrides the server default; a missing list takes the default.
        string[]? selection = req.StingrayTools ?? ParseList(opts.ServerToolsDefault);
        if (selection is not { Length: > 0 })
            return new ServerToolOutcome.NotSelected();

        // The pictures the built-in image tool makes for this request go into the answer (plan 1.2), and the pictures the user
        // attached are there for the edit tool (plan 6.2). Scoped to the request.
        using var pictures = ImageAttachments.Begin(InputImages(req.Messages));
        using var audio = AudioAttachments.Begin();
        using var video = VideoAttachments.Begin();

        var registry = ctx.RequestServices.GetRequiredService<ServerToolRegistry>();
        IReadOnlyList<IServerToolSource> sources;
        try
        {
            sources = Select(selection, registry);
        }
        catch (ServerToolSelectionException ex)
        {
            return Refusal(StatusCodes.Status400BadRequest, ex.Message);
        }
        if (sources.Count == 0)
            return new ServerToolOutcome.NotSelected();

        // Tool names the model will see: the client's own tools, then each server's tools as <server>__<tool>.
        var clientToolNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (OaiTool tool in req.Tools ?? [])
            if (tool.Function?.Name is { } name)
                clientToolNames.Add(name);

        var routes = new Dictionary<string, (IServerToolSource Source, string Tool)>(StringComparer.Ordinal);
        var serverTools = new List<OaiTool>();
        string listing = "";
        try
        {
            foreach (IServerToolSource source in sources)
            {
                listing = source.Name;
                foreach (ServerToolDefinition def in await source.ListAsync(ctx.RequestAborted))
                {
                    string exposed = ServerToolRegistry.ExposedName(source.Name, def.Name);
                    if (clientToolNames.Contains(exposed) || routes.ContainsKey(exposed))
                    {
                        return Refusal(StatusCodes.Status400BadRequest,
                            $"The server tool '{def.Name}' from MCP server '{source.Name}' would be named '{exposed}', " +
                            "which another tool in this request already has. Rename one of them.");
                    }
                    routes[exposed] = (source, def.Name);
                    serverTools.Add(new OaiTool("function", new OaiToolFunction(exposed, def.Description, def.InputSchema)));
                }
            }
        }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return Refusal(StatusCodes.Status503ServiceUnavailable,
                $"Could not list the tools of MCP server '{listing}': {ex.Message}", "server_error");
        }

        OaiTool[] runTools = [.. req.Tools ?? [], .. serverTools];
        int maxSteps = Math.Max(1, opts.ToolMaxSteps);
        var messages = new List<OaiMessage>(req.Messages!);
        var trace = new List<ServerToolTraceEntry>();
        var usage = new UsageTotals();

        for (int step = 1; ; step++)
        {
            var turn = req with { Stream = false, StreamOptions = null, Messages = [.. messages], Tools = runTools };
            (int status, byte[] body) = await RunTurnAsync(ctx, turn, inferenceService, metrics, options);
            if (status != StatusCodes.Status200OK)
            {
                // The turn refused or failed (400, 404, 422, 503, ...): the client gets that answer unchanged.
                return new ServerToolOutcome.Refused(status, body);
            }

            ChatCompletionResponse response = JsonSerializer.Deserialize(body, OpenTailStingrayJsonContext.Default.ChatCompletionResponse)
                ?? throw new InvalidOperationException("A model turn produced no response body.");
            usage.Add(response.Usage);

            ChatCompletionMessageView message = new(response.Choices[0].Message);
            OaiToolCall[] calls = message.ToolCalls;
            bool runServerCalls = calls.Length > 0
                && step < maxSteps
                && calls.All(c => c.Function?.Name is { } n && routes.ContainsKey(n));
            if (!runServerCalls)
            {
                return new ServerToolOutcome.Answer(response, trace, usage.ToUsage(), PicturesMade(),
                    AudioAttachments.Current is { } clips ? [.. clips] : [],
                    VideoAttachments.Current is { } videos ? [.. videos] : []);
            }

            messages.Add(new OaiMessage("assistant", ContentOf(message.Content),
                ToolCalls: calls, ReasoningContent: message.ReasoningContent));
            // Calls in one model turn are independent. Keep results and trace in model order.
            var results = await Task.WhenAll(calls.Select(call => RunServerCallAsync(ctx, call, routes, opts)));
            for (int i = 0; i < calls.Length; i++)
            {
                trace.Add(results[i].Trace);
                messages.Add(new OaiMessage("tool", JsonSerializer.SerializeToElement(results[i].Text), ToolCallId: calls[i].Id));
            }
        }
    }

    /// <summary>
    /// The OpenAI route's entry point: runs the loop and writes its outcome in the OpenAI shape. Returns false, having written nothing,
    /// when the request selects no server tool. Writes exactly what the route wrote before the loop was split out (plan 1.3).
    /// </summary>
    public static async Task<bool> TryRunAsync(
        HttpContext ctx,
        ChatCompletionRequest req,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        ServerToolOutcome outcome = await RunAsync(ctx, req, inferenceService, metrics, options);
        switch (outcome)
        {
            case ServerToolOutcome.NotSelected:
                return false;
            case ServerToolOutcome.Refused refused:
                ctx.Response.StatusCode = refused.Status;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.Body.WriteAsync(refused.Body, ctx.RequestAborted);
                return true;
            case ServerToolOutcome.Answer answer:
                await WriteAnswerAsync(ctx, answer.Last, answer.Trace, answer.Usage, answer.Pictures, answer.Audio ?? [], answer.Video ?? [],
                    req.Stream == true, req.StreamOptions?.IncludeUsage == true);
                return true;
            default:
                throw new InvalidOperationException("Unknown server tool outcome.");
        }
    }

    /// <summary>A refusal with the OpenAI-shaped error body that every route's error writer uses.</summary>
    internal static ServerToolOutcome Refusal(int status, string message, string type = "invalid_request_error") =>
        new ServerToolOutcome.Refused(status,
            JsonSerializer.SerializeToUtf8Bytes(new ErrorResponse(type, message), OpenTailStingrayJsonContext.Default.ErrorResponse));

    /// <summary>The pictures the built-in image tool has made in the running request, as copies (the collector is disposed on return).</summary>
    private static IReadOnlyList<byte[]> PicturesMade() => ImageAttachments.Current is { } made ? [.. made] : [];

    /// <summary>Server names a request selects (<c>*</c> = every configured server). Throws for a name that is not configured.</summary>
    internal static IReadOnlyList<IServerToolSource> Select(string[] names, ServerToolRegistry registry)
    {
        string[] wanted = [.. names.Select(n => n.Trim())];
        if (wanted.Contains("*")) return registry.Sources;

        var chosen = new List<IServerToolSource>(wanted.Length);
        foreach (string name in wanted.Distinct(StringComparer.Ordinal))
        {
            IServerToolSource source = registry.Find(name) ?? throw new ServerToolSelectionException(
                $"stingray_tools names MCP server '{name}', which is not configured. Configured servers: " +
                (registry.Names.Count == 0 ? "none" : string.Join(", ", registry.Names)) + ".");
            chosen.Add(source);
        }
        return chosen;
    }

    /// <summary>A comma-separated server list, or null when empty or blank.</summary>
    internal static string[]? ParseList(string? spec) =>
        string.IsNullOrWhiteSpace(spec)
            ? null
            : spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    /// <summary>Cuts a result to <paramref name="maxChars"/> and marks the cut.</summary>
    internal static string Truncate(string text, int maxChars) =>
        text.Length <= maxChars ? text : text[..maxChars] + "\n[truncated]";

    /// <summary>
    /// Runs one model turn through the ordinary chat path with the response body captured, so the status and body can be
    /// inspected before anything reaches the client. Restores the real body whatever happens.
    /// </summary>
    private static async Task<(int Status, byte[] Body)> RunTurnAsync(
        HttpContext ctx,
        ChatCompletionRequest turn,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        Stream real = ctx.Response.Body;
        using var captured = new MemoryStream();
        ctx.Response.Body = captured;
        try
        {
            await OpenAiEndpoints.ExecuteChatAsync(ctx, turn, inferenceService, metrics, options);
            return (ctx.Response.StatusCode, captured.ToArray());
        }
        finally
        {
            ctx.Response.Body = real;
        }
    }

    /// <summary>
    /// Runs one server tool call. Every outcome becomes result text for the model: a failure, a timeout or a bad argument
    /// is an <c>Error:</c> result, not an HTTP error. A client disconnect is the one exception, and it propagates.
    /// </summary>
    private static async Task<(string Text, ServerToolTraceEntry Trace)> RunServerCallAsync(
        HttpContext ctx,
        OaiToolCall call,
        IReadOnlyDictionary<string, (IServerToolSource Source, string Tool)> routes,
        OpenTailStingrayServerOptions opts)
    {
        string exposed = call.Function?.Name ?? "";
        string arguments = call.Function?.Arguments ?? "{}";
        (IServerToolSource source, string tool) = routes[exposed];
        long started = Stopwatch.GetTimestamp();
        string? error = null;
        string text;
        var limit = TimeSpan.FromSeconds(Math.Max(opts.ToolTimeoutSeconds, source.LongestCall.TotalSeconds));
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
            cts.CancelAfter(limit);
            using var parsed = JsonDocument.Parse(string.IsNullOrWhiteSpace(arguments) ? "{}" : arguments);
            text = await source.CallAsync(tool, parsed.RootElement, cts.Token);
        }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
        {
            throw;
        }
        catch (OperationCanceledException)
        {
            error = $"the tool call did not finish within {limit.TotalSeconds:0} seconds";
            text = "Error: " + error;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            text = "Error: " + error;
        }

        string shown = Truncate(text, opts.ToolResultMaxChars);
        var trace = new ServerToolTraceEntry(exposed, arguments, shown.Length,
            Math.Round(Stopwatch.GetElapsedTime(started).TotalSeconds, 3), error);
        return (shown, trace);
    }

    /// <summary>Writes the final answer as one JSON object, or as the SSE frames the ordinary streaming path writes.</summary>
    private static async Task WriteAnswerAsync(
        HttpContext ctx,
        ChatCompletionResponse last,
        List<ServerToolTraceEntry> trace,
        ChatUsage usage,
        IReadOnlyList<byte[]> pictures,
        IReadOnlyList<byte[]> audio,
        IReadOnlyList<byte[]> video,
        bool stream,
        bool includeUsage)
    {
        ChatCompletionResponse answer = last with
        {
            Usage = usage,
            StingrayToolTrace = trace.Count > 0 ? trace.ToArray() : null,
            StingraySources = OpenTail.Stingray.Server.Collections.CollectionChat.SourcesFrom(ctx),
            StingrayImages = pictures.Count > 0
                ? pictures.Select(png => new ChatImageResponse("image/png", Convert.ToBase64String(png))).ToArray()
                : null,
            StingrayAudio = audio.Count > 0
                ? audio.Select(wav => new ChatAudioResponse("audio/wav", Convert.ToBase64String(wav))).ToArray()
                : null,
            StingrayVideo = video.Count > 0
                ? video.Select(mp4 => new ChatVideoResponse("video/mp4", Convert.ToBase64String(mp4))).ToArray()
                : null,
        };

        if (!stream)
        {
            string json = JsonSerializer.Serialize(answer, OpenTailStingrayJsonContext.Default.ChatCompletionResponse);
            if (answer.StingrayImages is { Length: > 0 } jsonPictures)
                json = WithImageParts(json, jsonPictures);
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(json, ctx.RequestAborted);
            return;
        }

        // Same frame order as HandleStreaming: role, reasoning, content, tool calls, finish, usage (if asked), [DONE].
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        ctx.Response.Headers.Connection = "keep-alive";

        ChatCompletionMessageView message = new(answer.Choices[0].Message);
        await EmitAsync(ctx, Chunk(answer, new ChunkDelta("assistant", null), null));
        if (!string.IsNullOrEmpty(message.ReasoningContent))
            await EmitAsync(ctx, Chunk(answer, new ChunkDelta(null, null, message.ReasoningContent), null));
        if (!string.IsNullOrEmpty(message.Content))
            await EmitAsync(ctx, Chunk(answer, new ChunkDelta(null, message.Content), null));
        // The pictures come after the text that announced them, as named events (features plan 1.3). Clients that do not know
        // the event skip it: it is not a data frame.
        if (answer.StingrayImages is { Length: > 0 } drawn)
        {
            for (int i = 0; i < drawn.Length; i++)
            {
                string picture = JsonSerializer.Serialize(new ChatImageEvent(i, drawn[i].MimeType, drawn[i].Base64),
                    OpenTailStingrayJsonContext.Default.ChatImageEvent);
                await ctx.Response.WriteAsync($"event: stingray_image\ndata: {picture}\n\n", ctx.RequestAborted);
            }
        }
        if (answer.StingrayAudio is { Length: > 0 } clips)
        {
            for (int i = 0; i < clips.Length; i++)
            {
                string clip = JsonSerializer.Serialize(new ChatAudioEvent(i, clips[i].MimeType, clips[i].Base64),
                    OpenTailStingrayJsonContext.Default.ChatAudioEvent);
                await ctx.Response.WriteAsync($"event: stingray_audio\ndata: {clip}\n\n", ctx.RequestAborted);
            }
        }
        if (answer.StingrayVideo is { Length: > 0 } videos)
        {
            for (int i = 0; i < videos.Length; i++)
            {
                string clip = JsonSerializer.Serialize(new ChatVideoEvent(i, videos[i].MimeType, videos[i].Base64),
                    OpenTailStingrayJsonContext.Default.ChatVideoEvent);
                await ctx.Response.WriteAsync($"event: stingray_video\ndata: {clip}\n\n", ctx.RequestAborted);
            }
        }
        if (message.ToolCalls.Length > 0)
        {
            OaiToolCallDelta[] deltas = [.. message.ToolCalls.Select((c, i) => new OaiToolCallDelta(i, c.Id, c.Type, c.Function))];
            await EmitAsync(ctx, Chunk(answer, new ChunkDelta(null, null, null, deltas), null));
        }
        await EmitAsync(ctx, Chunk(answer, new ChunkDelta(null, null), answer.Choices[0].FinishReason));
        if (includeUsage)
        {
            await EmitAsync(ctx, new ChatCompletionChunk(answer.Id, "chat.completion.chunk", answer.Created, answer.Model, [], usage));
        }
        await ctx.Response.WriteAsync("data: [DONE]\n\n", ctx.RequestAborted);
        await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
    }

    /// <summary>
    /// The pictures in the request's messages: each <c>image_url</c> content part whose URL is a base64 data URL, decoded to its bytes.
    /// Other URLs are not fetched (the server does not fetch remote content). Plan 6.2.
    /// </summary>
    internal static List<byte[]> InputImages(OaiMessage[]? messages)
    {
        var pictures = new List<byte[]>();
        if (messages is null) return pictures;
        foreach (var message in messages)
        {
            if (message.Content is not { ValueKind: JsonValueKind.Array } parts) continue;
            foreach (var part in parts.EnumerateArray())
            {
                if (part.ValueKind != JsonValueKind.Object || !part.TryGetProperty("type", out var type) || type.GetString() != "image_url"
                    || !part.TryGetProperty("image_url", out var image) || !image.TryGetProperty("url", out var url) || url.GetString() is not { } text
                    || !text.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
                    continue;
                int comma = text.IndexOf(',');
                if (comma < 0) continue;
                try
                {
                    pictures.Add(Convert.FromBase64String(text[(comma + 1)..]));
                }
                catch (FormatException)
                {
                    // A malformed data URL is not a picture; the model is not shown it.
                }
            }
        }
        return pictures;
    }

    /// <summary>
    /// Re-shapes the answer's message content as an OpenAI content-part array: the text, then each picture as an
    /// <c>image_url</c> part with a data URL (features plan 1.3). The <c>stingray_images</c> field stays too.
    /// </summary>
    internal static string WithImageParts(string json, ChatImageResponse[] pictures)
    {
        var root = JsonNode.Parse(json)!.AsObject();
        var message = root["choices"]!.AsArray()[0]!["message"]!.AsObject();
        string text = message["content"]?.GetValue<string>() ?? string.Empty;

        var parts = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text });
        foreach (var picture in pictures)
        {
            parts.Add(new JsonObject
            {
                ["type"] = "image_url",
                ["image_url"] = new JsonObject { ["url"] = $"data:{picture.MimeType};base64,{picture.Base64}" },
            });
        }
        message["content"] = parts;
        return root.ToJsonString();
    }

    private static ChatCompletionChunk Chunk(ChatCompletionResponse answer, ChunkDelta delta, string? finishReason) =>
        new(answer.Id, "chat.completion.chunk", answer.Created, answer.Model, [new ChunkChoice(0, delta, finishReason)]);

    private static Task EmitAsync(HttpContext ctx, ChatCompletionChunk chunk) =>
        OpenAiEndpoints.WriteEvent(ctx.Response, JsonSerializer.Serialize(chunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));

    private static JsonElement? ContentOf(string? text) =>
        text is null ? null : JsonSerializer.SerializeToElement(text);

    /// <summary>Token counts summed over the model turns of one request.</summary>
    private sealed class UsageTotals
    {
        private int _prompt;
        private int _completion;
        private int _reasoning;
        private int _cached;
        private bool _anyReasoning;
        private bool _anyCached;

        public void Add(ChatUsage usage)
        {
            _prompt += usage.PromptTokens;
            _completion += usage.CompletionTokens;
            if (usage.CompletionTokensDetails is { } reasoning)
            {
                _reasoning += reasoning.ReasoningTokens;
                _anyReasoning = true;
            }
            if (usage.PromptTokensDetails is { } cached)
            {
                _cached += cached.CachedTokens;
                _anyCached = true;
            }
        }

        public ChatUsage ToUsage() => new(
            _prompt,
            _completion,
            _prompt + _completion,
            _anyReasoning ? new CompletionTokensDetails(_reasoning) : null,
            _anyCached ? new PromptTokensDetails(_cached) : null);
    }

    /// <summary>The assistant message's fields the loop reads, with the tool-call array never null.</summary>
    private readonly record struct ChatCompletionMessageView(OaiAssistantMessage Message)
    {
        public string? Content => Message.Content;
        public string? ReasoningContent => Message.ReasoningContent;
        public OaiToolCall[] ToolCalls => Message.ToolCalls ?? [];
    }

    private sealed class ServerToolSelectionException(string message) : Exception(message);
}
