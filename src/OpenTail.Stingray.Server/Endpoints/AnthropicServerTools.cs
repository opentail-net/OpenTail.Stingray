using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Server tools on <c>/v1/messages</c> (features plan 1.3, option A). The Anthropic request is converted to the OpenAI chat shape,
/// the server tool loop runs on it (its turns are ordinary chat turns), and the answer is written as Anthropic content blocks:
/// text, thinking, <c>tool_use</c> for the client's own tools, and <c>image</c> for the pictures the tools made. A refusal keeps its
/// status and gets the Anthropic error shape. Remote image URLs are not fetched (the server does not fetch remote content), so an
/// image block without base64 data is left out of the prompt.
/// </summary>
internal static class AnthropicServerTools
{
    private const string DefaultPictureType = "image/png";

    /// <summary>True when the request selects server tools: its own list, or the server default when it has none.</summary>
    internal static bool Selected(AnthropicMessageRequest req, OpenTailStingrayServerOptions opts) =>
        (req.StingrayTools ?? ServerToolLoop.ParseList(opts.ServerToolsDefault)) is { Length: > 0 };

    /// <summary>
    /// Runs the loop and writes its answer in the Anthropic shape. Returns false, having written nothing, when the loop selects no
    /// server, so the caller takes the engine path as it does without server tools.
    /// </summary>
    internal static async Task<bool> TryHandleAsync(
        HttpContext ctx,
        AnthropicMessageRequest req,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        ServerToolOutcome outcome = await ServerToolLoop.RunAsync(ctx, ToChatRequest(req), inferenceService, metrics, options);
        switch (outcome)
        {
            case ServerToolOutcome.NotSelected:
                return false;
            case ServerToolOutcome.Refused refused:
                await WriteErrorAsync(ctx, refused);
                return true;
            case ServerToolOutcome.Answer answer:
                AnthropicMessageResponse response = ToAnthropic(answer);
                if (req.Stream == true)
                    await WriteStreamAsync(ctx, response);
                else
                    await WriteJsonAsync(ctx, response);
                return true;
            default:
                throw new InvalidOperationException("Unknown server tool outcome.");
        }
    }

    // ── Request: Anthropic to the OpenAI chat shape ─────────────────────────────

    /// <summary>Converts the Anthropic request to the OpenAI chat request the server tool loop runs. Thinking is not carried over.</summary>
    internal static ChatCompletionRequest ToChatRequest(AnthropicMessageRequest req)
    {
        var messages = new List<OaiMessage>();
        string? system = AnthropicEndpoints.ExtractTextContent(req.System);
        if (!string.IsNullOrEmpty(system))
            messages.Add(new OaiMessage("system", JsonSerializer.SerializeToElement(system)));
        foreach (AnthropicMessage message in req.Messages ?? [])
            messages.AddRange(ConvertMessage(message));

        OaiTool[] tools = (req.Tools ?? [])
            .Where(t => t.Name is not null)
            .Select(t => new OaiTool("function", new OaiToolFunction(t.Name!, t.Description, t.InputSchema)))
            .ToArray();

        return new ChatCompletionRequest(
            Model: req.Model,
            Messages: [.. messages],
            MaxTokens: req.MaxTokens,
            Temperature: req.Temperature,
            TopP: req.TopP,
            Stream: false,
            LogitBias: null,
            ResponseFormat: null,
            Tools: tools.Length > 0 ? tools : null,
            TopK: req.TopK,
            Stop: req.StopSequences is { Length: > 0 } stops ? JsonSerializer.SerializeToElement(stops) : null,
            StingrayTools: req.StingrayTools);
    }

    /// <summary>
    /// One Anthropic message as OpenAI messages. An assistant message keeps its text and its <c>tool_use</c> blocks as tool calls. A user
    /// message's <c>tool_result</c> blocks become <c>tool</c> messages, placed before the user's own text, which is what the OpenAI shape needs.
    /// </summary>
    private static IEnumerable<OaiMessage> ConvertMessage(AnthropicMessage message)
    {
        bool assistant = string.Equals(message.Role, "assistant", StringComparison.Ordinal);
        string role = assistant ? "assistant" : "user";
        JsonElement? content = message.Content;

        if (content is not { ValueKind: JsonValueKind.Array } blocks)
        {
            string plain = content is { ValueKind: JsonValueKind.String } text ? text.GetString() ?? "" : "";
            yield return new OaiMessage(role, JsonSerializer.SerializeToElement(plain));
            yield break;
        }

        var parts = new List<(string Type, string? Text, string? Url)>();
        var toolCalls = new List<OaiToolCall>();
        var toolResults = new List<OaiMessage>();
        foreach (JsonElement block in blocks.EnumerateArray())
        {
            switch (StringProperty(block, "type"))
            {
                case "text":
                    parts.Add(("text", StringProperty(block, "text"), null));
                    break;
                case "image":
                    if (ImageUrl(block) is { } url)
                        parts.Add(("image_url", null, url));
                    break;
                case "tool_use" when assistant:
                    toolCalls.Add(new OaiToolCall(StringProperty(block, "id"), "function",
                        new OaiToolCallFunction(StringProperty(block, "name"), InputJson(block))));
                    break;
                case "tool_result":
                    toolResults.Add(new OaiMessage("tool", JsonSerializer.SerializeToElement(ToolResultText(block)),
                        ToolCallId: StringProperty(block, "tool_use_id")));
                    break;
                default:
                    // thinking, and any block this route does not read, are left out, as the engine route leaves thinking out by default.
                    break;
            }
        }

        foreach (OaiMessage result in toolResults)
            yield return result;

        if (assistant)
        {
            string joined = string.Concat(parts.Where(p => p.Type == "text").Select(p => p.Text));
            if (joined.Length > 0 || toolCalls.Count > 0)
            {
                yield return new OaiMessage("assistant",
                    joined.Length > 0 ? JsonSerializer.SerializeToElement(joined) : null,
                    ToolCalls: toolCalls.Count > 0 ? toolCalls.ToArray() : null);
            }
            yield break;
        }

        if (parts.Count == 0)
            yield break;
        if (parts.All(p => p.Type == "text"))
            yield return new OaiMessage("user", JsonSerializer.SerializeToElement(string.Concat(parts.Select(p => p.Text))));
        else
            yield return new OaiMessage("user", ContentParts(parts));
    }

    /// <summary>The content-part array the OpenAI shape uses for text and pictures, built without reflection.</summary>
    private static JsonElement ContentParts(IEnumerable<(string Type, string? Text, string? Url)> parts)
    {
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartArray();
            foreach (var part in parts)
            {
                writer.WriteStartObject();
                if (part.Type == "text")
                {
                    writer.WriteString("type", "text");
                    writer.WriteString("text", part.Text);
                }
                else
                {
                    writer.WriteString("type", "image_url");
                    writer.WriteStartObject("image_url");
                    writer.WriteString("url", part.Url);
                    writer.WriteEndObject();
                }
                writer.WriteEndObject();
            }
            writer.WriteEndArray();
        }
        using JsonDocument document = JsonDocument.Parse(stream.ToArray());
        return document.RootElement.Clone();
    }

    /// <summary>The data URL of a base64 image block, or null for a source the server does not read (a remote URL).</summary>
    private static string? ImageUrl(JsonElement block)
    {
        if (!block.TryGetProperty("source", out JsonElement source) || source.ValueKind != JsonValueKind.Object)
            return null;
        if (StringProperty(source, "type") != "base64")
            return null;
        string media = StringProperty(source, "media_type");
        string data = StringProperty(source, "data");
        if (data.Length == 0) return null;
        return $"data:{(media.Length > 0 ? media : DefaultPictureType)};base64,{data}";
    }

    /// <summary>A <c>tool_use</c> block's input as the JSON text of a tool call's arguments.</summary>
    private static string InputJson(JsonElement block) =>
        block.TryGetProperty("input", out JsonElement input) ? input.GetRawText() : "{}";

    /// <summary>A <c>tool_result</c> block's content as text: a string, or the text blocks of an array.</summary>
    private static string ToolResultText(JsonElement block)
    {
        if (!block.TryGetProperty("content", out JsonElement content)) return "";
        if (content.ValueKind == JsonValueKind.String) return content.GetString() ?? "";
        if (content.ValueKind != JsonValueKind.Array) return "";
        var text = new StringBuilder();
        foreach (JsonElement part in content.EnumerateArray())
            if (StringProperty(part, "type") == "text")
                text.Append(StringProperty(part, "text"));
        return text.ToString();
    }

    private static string StringProperty(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? ""
            : "";

    // ── Answer: the OpenAI answer as Anthropic content blocks ─────────────────

    /// <summary>
    /// The answer as an Anthropic message: a thinking block when there is reasoning, the text, a <c>tool_use</c> block for each client tool
    /// call, and an <c>image</c> block for each picture the tools made. The stop reason and usage follow the engine route's rules.
    /// </summary>
    internal static AnthropicMessageResponse ToAnthropic(ServerToolOutcome.Answer answer)
    {
        CompletionChoice choice = answer.Last.Choices[0];
        OaiAssistantMessage message = choice.Message;
        var content = new List<AContent>();

        if (!string.IsNullOrEmpty(message.ReasoningContent))
            content.Add(new AContent("thinking", Thinking: message.ReasoningContent,
                Signature: AnthropicEndpoints.MakeSignatureStub(message.ReasoningContent)));
        if (!string.IsNullOrEmpty(message.Content))
            content.Add(new AContent("text", Text: message.Content));

        OaiToolCall[] calls = message.ToolCalls ?? [];
        foreach (OaiToolCall call in calls)
            content.Add(new AContent("tool_use", Id: call.Id, Name: call.Function?.Name, Input: ParseArguments(call.Function?.Arguments)));

        foreach (byte[] picture in answer.Pictures)
            content.Add(new AContent("image", Source: new AImageSource("base64", DefaultPictureType, Convert.ToBase64String(picture))));
        foreach (byte[] audio in answer.Audio ?? [])
            content.Add(new AContent("audio", Source: new AImageSource("base64", "audio/wav", Convert.ToBase64String(audio))));
        foreach (byte[] video in answer.Video ?? [])
            content.Add(new AContent("video", Source: new AImageSource("base64", "video/mp4", Convert.ToBase64String(video))));

        if (content.Count == 0)
            content.Add(new AContent("text", Text: ""));

        int cached = Math.Clamp(answer.Usage.PromptTokensDetails?.CachedTokens ?? 0, 0, answer.Usage.PromptTokens);
        string stop = AnthropicEndpoints.DetermineStopReason(calls.Length > 0, false, choice.FinishReason == "length");
        string id = "msg_" + answer.Last.Id.Replace("chatcmpl-", "", StringComparison.Ordinal);
        return new AnthropicMessageResponse(id, "message", "assistant", content.ToArray(), answer.Last.Model, stop,
            new AUsage(answer.Usage.PromptTokens - cached, answer.Usage.CompletionTokens, cached));
    }

    /// <summary>A tool call's arguments as JSON. Arguments that are not JSON become an empty object, as the engine route does.</summary>
    private static JsonElement ParseArguments(string? arguments)
    {
        try
        {
            using var parsed = JsonDocument.Parse(string.IsNullOrWhiteSpace(arguments) ? "{}" : arguments);
            return parsed.RootElement.Clone();
        }
        catch (JsonException)
        {
            using var empty = JsonDocument.Parse("{}");
            return empty.RootElement.Clone();
        }
    }

    // ── Writing ───────────────────────────────────────────────────────────────

    private static async Task WriteErrorAsync(HttpContext ctx, ServerToolOutcome.Refused refused)
    {
        (string type, string message) = ErrorParts(refused.Body);
        ctx.Response.StatusCode = refused.Status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new AErrorResponse(type, message), OpenTailStingrayJsonContext.Default.AErrorResponse),
            ctx.RequestAborted);
    }

    /// <summary>The type and message of an OpenAI-shaped error body; a body that is not one is passed through as the message.</summary>
    private static (string Type, string Message) ErrorParts(byte[] body)
    {
        try
        {
            using var document = JsonDocument.Parse(body);
            JsonElement root = document.RootElement;
            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("message", out JsonElement message) && message.ValueKind == JsonValueKind.String)
            {
                string type = StringProperty(root, "type");
                return (type.Length > 0 ? type : "invalid_request_error", message.GetString() ?? "");
            }
        }
        catch (JsonException)
        {
            // Not JSON: the text below is the message.
        }
        return ("invalid_request_error", Encoding.UTF8.GetString(body));
    }

    private static async Task WriteJsonAsync(HttpContext ctx, AnthropicMessageResponse response)
    {
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(response, OpenTailStingrayJsonContext.Default.AnthropicMessageResponse),
            ctx.RequestAborted);
    }

    /// <summary>
    /// The answer as the Anthropic event stream: <c>message_start</c>, one start, delta and stop per block (an image block has no delta),
    /// <c>message_delta</c> and <c>message_stop</c>. The final turn is sent once the loop has finished, not token by token.
    /// </summary>
    private static async Task WriteStreamAsync(HttpContext ctx, AnthropicMessageResponse response)
    {
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        ctx.Response.Headers.Connection = "keep-alive";

        var start = new AMessageStartEvent("message_start", new AMessageStartInner(response.Id, "message", "assistant", response.Model, null,
            new AUsage(response.Usage.InputTokens, 0, response.Usage.CacheReadInputTokens)));
        await WriteFrameAsync(ctx, "message_start", JsonSerializer.Serialize(start, OpenTailStingrayJsonContext.Default.AMessageStartEvent));

        for (int index = 0; index < response.Content.Length; index++)
        {
            AContent block = response.Content[index];
            switch (block.Type)
            {
                case "text":
                    await WriteBlockStartAsync(ctx, index, new AContentBlock("text", Text: ""));
                    await WriteDeltaAsync(ctx, index, new AContentDelta("text_delta", Text: block.Text));
                    await WriteBlockStopAsync(ctx, index);
                    break;
                case "thinking":
                    await WriteBlockStartAsync(ctx, index, new AContentBlock("thinking", Thinking: ""));
                    await WriteDeltaAsync(ctx, index, new AContentDelta("thinking_delta", Thinking: block.Thinking));
                    if (block.Signature is not null)
                        await WriteDeltaAsync(ctx, index, new AContentDelta("signature_delta", Signature: block.Signature));
                    await WriteBlockStopAsync(ctx, index);
                    break;
                case "tool_use":
                    await WriteBlockStartAsync(ctx, index, new AContentBlock("tool_use", Id: block.Id, Name: block.Name, Input: EmptyObject()));
                    await WriteDeltaAsync(ctx, index, new AContentDelta("input_json_delta", PartialJson: block.Input?.GetRawText() ?? "{}"));
                    await WriteBlockStopAsync(ctx, index);
                    break;
                case "image":
                    await WriteBlockStartAsync(ctx, index, new AContentBlock("image", Source: block.Source));
                    await WriteBlockStopAsync(ctx, index);
                    break;
            }
        }

        var delta = new AMessageDeltaEvent("message_delta", new AMessageDelta(response.StopReason, response.StopSequence),
            new AUsage(response.Usage.InputTokens, response.Usage.OutputTokens, response.Usage.CacheReadInputTokens));
        await WriteFrameAsync(ctx, "message_delta", JsonSerializer.Serialize(delta, OpenTailStingrayJsonContext.Default.AMessageDeltaEvent));
        await WriteFrameAsync(ctx, "message_stop", JsonSerializer.Serialize(new ATypeOnly("message_stop"), OpenTailStingrayJsonContext.Default.ATypeOnly));
    }

    private static JsonElement EmptyObject()
    {
        using var empty = JsonDocument.Parse("{}");
        return empty.RootElement.Clone();
    }

    private static async Task WriteBlockStartAsync(HttpContext ctx, int index, AContentBlock block)
    {
        var frame = new AContentBlockStartEvent("content_block_start", index, block);
        await WriteFrameAsync(ctx, "content_block_start", JsonSerializer.Serialize(frame, OpenTailStingrayJsonContext.Default.AContentBlockStartEvent));
    }

    private static async Task WriteDeltaAsync(HttpContext ctx, int index, AContentDelta delta)
    {
        var frame = new AContentBlockDeltaEvent("content_block_delta", index, delta);
        await WriteFrameAsync(ctx, "content_block_delta", JsonSerializer.Serialize(frame, OpenTailStingrayJsonContext.Default.AContentBlockDeltaEvent));
    }

    private static async Task WriteBlockStopAsync(HttpContext ctx, int index)
    {
        var frame = new AContentBlockStopEvent("content_block_stop", index);
        await WriteFrameAsync(ctx, "content_block_stop", JsonSerializer.Serialize(frame, OpenTailStingrayJsonContext.Default.AContentBlockStopEvent));
    }

    private static async Task WriteFrameAsync(HttpContext ctx, string eventName, string data)
    {
        await ctx.Response.WriteAsync($"event: {eventName}\ndata: {data}\n\n", ctx.RequestAborted);
        await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
    }
}
