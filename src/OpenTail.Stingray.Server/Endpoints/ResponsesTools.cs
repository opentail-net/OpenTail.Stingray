using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Function tools on <c>/v1/responses</c> (OpenAI's Responses API, which the Agents SDK and newer clients use). The input
/// items (messages, <c>function_call</c>, <c>function_call_output</c>) become the chat-completions messages the server
/// already renders, so the chat template, tool-call parsing, argument typing and validation are the chat endpoint's.
/// Calls come back as <c>function_call</c> output items. Until 2026-12-11 this endpoint refused tools.
/// <para>
/// Scope: function tools; <c>tool_choice</c> auto (default) and none; <c>reasoning.effort</c> passed to the template
/// like the chat endpoint's <c>reasoning_effort</c>. Streaming sends each item whole once generation ends (the text and
/// the arguments each as one delta). Reasoning is not returned as an output item.
/// </para>
/// </summary>
internal static class ResponsesTools
{
    /// <summary>Null when the request's tools, tool_choice and reasoning are usable here; otherwise why not.</summary>
    internal static string? Validate(ResponsesRequest r)
    {
        if (r.Tools is { } tools && tools.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined))
        {
            if (tools.ValueKind != JsonValueKind.Array) return "tools must be an array";
            int i = 0;
            foreach (var t in tools.EnumerateArray())
            {
                if (t.ValueKind != JsonValueKind.Object || !t.TryGetProperty("type", out var type) || type.ValueKind != JsonValueKind.String)
                    return $"tools[{i}] must be an object with a string type";
                if (type.GetString() != "function")
                    return $"tools[{i}]: only function tools are supported on /v1/responses (got '{type.GetString()}')";
                if (!t.TryGetProperty("name", out var name) || name.ValueKind != JsonValueKind.String || string.IsNullOrEmpty(name.GetString()))
                    return $"tools[{i}] needs a string name";
                i++;
            }
        }
        if (r.ToolChoice is { } tc && tc.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined)
            && !(tc.ValueKind == JsonValueKind.String && tc.GetString() is "auto" or "none"))
            return "tool_choice: only 'auto' and 'none' are supported on /v1/responses (use /v1/chat/completions to force a call)";
        if (r.Reasoning is { } re && re.ValueKind is not (JsonValueKind.Null or JsonValueKind.Undefined))
        {
            if (re.ValueKind != JsonValueKind.Object) return "reasoning must be an object";
            if (re.TryGetProperty("effort", out var effort) && effort.ValueKind is not (JsonValueKind.String or JsonValueKind.Null))
                return "reasoning.effort must be a string";
        }
        return null;
    }

    internal static async Task HandleAsync(HttpContext ctx, ResponsesRequest req, IInferenceEngine engine,
        ChatTemplateRenderer chatTemplate, OpenTailStingrayServerOptions opts, ServerMetrics metrics)
    {
        bool choiceNone = req.ToolChoice is { ValueKind: JsonValueKind.String } tc && tc.GetString() == "none";
        OaiTool[]? tools = choiceNone ? null : ToOaiTools(req.Tools);
        OaiMessage[] messages = ToOaiMessages(req);

        string? effort = req.Reasoning is { ValueKind: JsonValueKind.Object } re && re.TryGetProperty("effort", out var e)
            && e.ValueKind == JsonValueKind.String ? e.GetString() : null;
        bool enableThinking = !chatTemplate.ModelDefaultsThinkingOff && !opts.DisableThinking;
        Dictionary<string, object?>? templateVars = null;
        if (effort is not null)
        {
            if (effort is "none" or "minimal" or "off") enableThinking = false;
            else if (!opts.DisableThinking) enableThinking = true;
            templateVars = new() { ["reasoning_effort"] = chatTemplate.NormalizeReasoningEffort(enableThinking ? effort : "off") };
        }

        var chatReq = new ChatCompletionRequest(req.Model, messages, req.MaxOutputTokens, req.Temperature, req.TopP,
            Stream: false, LogitBias: null, ResponseFormat: null, Tools: tools);
        var adapter = chatTemplate.ToolCallAdapter;
        string prompt;
        string? canonical;
        try
        {
            var (rich, toolDefs) = OpenAiEndpoints.BuildRichMessageList(chatReq, adapter, [], [], preserveThinking: false,
                nativeReasoning: chatTemplate.ReadsReasoningContent && !opts.DisableThinking,
                objectArguments: chatTemplate.RequiresObjectArguments);
            prompt = chatTemplate.Format(rich, enableThinking, toolDefs, templateVars: templateVars);
            canonical = chatTemplate.Format(rich, enableThinking, toolDefs, addGenerationPrompt: false, templateVars: templateVars);
        }
        catch (ChatTemplateException ex)
        {
            await ResponsesEndpoints.WriteBadRequestAsync(ctx, "The chat template rejected the conversation: " + ex.Message);
            return;
        }
        if (!prompt.StartsWith(canonical, StringComparison.Ordinal)) canonical = null;

        var sp = SamplingParamsBuilder.Build(opts, temperature: req.Temperature, topP: req.TopP, maxTokens: req.MaxOutputTokens,
            thinkingDisabled: !enableThinking,
            keepAnswerRoom: chatTemplate.ThinkingLeavesAnswerRoom);
        using var timing = metrics.BeginServingRequest("openai.responses", engine.ModelId, ctx.RequestAborted);

        var text = new StringBuilder();
        int promptTokens = 0;
        long tokenCount = 0;
        try
        {
            await foreach (var chunk in engine.GenerateChunksAsync(prompt, sp, ctx.RequestAborted, canonical))
            {
                if (chunk.Kind == GenerateChunkKind.Usage) { promptTokens = chunk.PromptTokens; timing.MarkAdmitted(); continue; }
                if (chunk.Kind == GenerateChunkKind.Stop) { timing.EngineStats = chunk.Stats; continue; }
                timing.MarkFirstToken();
                tokenCount++;
                if (chunk.Kind == GenerateChunkKind.Text) text.Append(chunk.Text);
            }
        }
        catch (ContextLimitExceededException ex)
        {
            await ResponsesEndpoints.WriteContextLimitAsync(ctx, ex);
            return;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            await GenerationFailure.WriteAsync(ctx, ex);
            return;
        }
        timing.MarkGenerationComplete();

        string plain;
        IReadOnlyList<ParsedToolCall> calls;
        if (tools is { Length: > 0 })
        {
            var parsed = adapter.Parse(text.ToString());
            plain = parsed.PlainText;
            calls = ToolCallValidation.Coerce(parsed.Calls, tools);
            if (calls.Count > 0 && ToolCallValidation.Errors(calls, tools) is { Count: > 0 } errors)
            {
                ctx.Response.StatusCode = 422;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(JsonSerializer.Serialize(new ErrorResponse("invalid_tool_call", string.Join("; ", errors)),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }
        }
        else
        {
            plain = text.ToString();
            calls = [];
        }

        var items = new List<RespOutputItem>();
        if (plain.Trim().Length > 0 || calls.Count == 0)
            items.Add(new RespOutputItem($"msg_{Guid.NewGuid():N}", "message", "assistant", [new RespContentPart("output_text", plain.Trim())],
                Status: "completed"));
        foreach (var call in calls)
            items.Add(new RespOutputItem($"fc_{Guid.NewGuid():N}", "function_call", null, null,
                CallId: $"call_{Guid.NewGuid():N}", Name: call.Name, Arguments: JinjaChatTemplate.SerializeToJson(call.Arguments),
                Status: "completed"));

        var usage = new RespUsage(promptTokens, (int)tokenCount, promptTokens + (int)tokenCount);
        string responseId = $"resp_{Guid.NewGuid():N}";
        long createdAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var final = new RespObject(responseId, "response", createdAt, engine.ModelId, "completed", items.ToArray(), usage,
            req.OpentailTiming == true ? OpenTailResponseTiming.From(timing) : null);

        if (req.Stream == true)
            await StreamItemsAsync(ctx, final, engine.ModelId);
        else
        {
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(JsonSerializer.Serialize(final, OpenTailStingrayJsonContext.Default.RespObject), ctx.RequestAborted);
        }
        timing.SetOutputTokens(tokenCount);
        metrics.RecordTokens(tokenCount);
    }

    /// <summary>The Responses event sequence for finished items: each message or function call added, filled and done.</summary>
    private static async Task StreamItemsAsync(HttpContext ctx, RespObject final, string modelId)
    {
        var res = ctx.Response;
        res.ContentType = "text/event-stream";
        res.Headers.CacheControl = "no-cache";
        var ctxJson = OpenTailStingrayJsonContext.Default;
        await ResponsesEndpoints.WriteEvent(res, "response.created", JsonSerializer.Serialize(new RespCreatedEvent("response.created",
            final with { Status = "in_progress", Output = [], Usage = new RespUsage(0, 0, 0), OpenTailTiming = null }), ctxJson.RespCreatedEvent));
        for (int i = 0; i < final.Output.Length; i++)
        {
            var item = final.Output[i];
            if (item.Type == "function_call")
            {
                await ResponsesEndpoints.WriteEvent(res, "response.output_item.added", JsonSerializer.Serialize(
                    new RespOutputItemAddedEvent("response.output_item.added", i, item with { Arguments = "", Status = "in_progress" }), ctxJson.RespOutputItemAddedEvent));
                await ResponsesEndpoints.WriteEvent(res, "response.function_call_arguments.delta", JsonSerializer.Serialize(
                    new RespFunctionCallArgumentsDeltaEvent("response.function_call_arguments.delta", item.Id, i, item.Arguments ?? ""), ctxJson.RespFunctionCallArgumentsDeltaEvent));
                await ResponsesEndpoints.WriteEvent(res, "response.function_call_arguments.done", JsonSerializer.Serialize(
                    new RespFunctionCallArgumentsDoneEvent("response.function_call_arguments.done", item.Id, i, item.Arguments ?? ""), ctxJson.RespFunctionCallArgumentsDoneEvent));
            }
            else
            {
                string txt = item.Content is { Length: > 0 } c ? c[0].Text : "";
                await ResponsesEndpoints.WriteEvent(res, "response.output_item.added", JsonSerializer.Serialize(
                    new RespOutputItemAddedEvent("response.output_item.added", i, item with { Content = [], Status = "in_progress" }), ctxJson.RespOutputItemAddedEvent));
                await ResponsesEndpoints.WriteEvent(res, "response.content_part.added", JsonSerializer.Serialize(
                    new RespContentPartAddedEvent("response.content_part.added", item.Id, i, 0, new RespContentPart("output_text", "")), ctxJson.RespContentPartAddedEvent));
                await ResponsesEndpoints.WriteEvent(res, "response.output_text.delta", JsonSerializer.Serialize(
                    new RespOutputTextDeltaEvent("response.output_text.delta", item.Id, i, 0, txt), ctxJson.RespOutputTextDeltaEvent));
                await ResponsesEndpoints.WriteEvent(res, "response.output_text.done", JsonSerializer.Serialize(
                    new RespOutputTextDoneEvent("response.output_text.done", item.Id, i, 0, txt), ctxJson.RespOutputTextDoneEvent));
            }
            await ResponsesEndpoints.WriteEvent(res, "response.output_item.done", JsonSerializer.Serialize(
                new RespOutputItemDoneEvent("response.output_item.done", i, item), ctxJson.RespOutputItemDoneEvent));
        }
        await ResponsesEndpoints.WriteEvent(res, "response.completed", JsonSerializer.Serialize(
            new RespCompletedEvent("response.completed", final with { OpenTailTiming = null }), ctxJson.RespCompletedEvent));
        await res.Body.FlushAsync(ctx.RequestAborted);
    }

    private static OaiTool[]? ToOaiTools(JsonElement? tools)
    {
        if (tools is not { ValueKind: JsonValueKind.Array } arr || arr.GetArrayLength() == 0) return null;
        var list = new List<OaiTool>();
        foreach (var t in arr.EnumerateArray())
        {
            string name = t.GetProperty("name").GetString()!;
            string? description = t.TryGetProperty("description", out var d) && d.ValueKind == JsonValueKind.String ? d.GetString() : null;
            JsonElement? parameters = t.TryGetProperty("parameters", out var p) && p.ValueKind == JsonValueKind.Object ? p.Clone() : null;
            list.Add(new OaiTool("function", new OaiToolFunction(name, description, parameters)));
        }
        return list.ToArray();
    }

    /// <summary>
    /// Responses input items as chat messages: messages keep their role and text; consecutive <c>function_call</c> items
    /// become one assistant message's tool_calls; <c>function_call_output</c> becomes a tool message; reasoning items are skipped.
    /// </summary>
    internal static OaiMessage[] ToOaiMessages(ResponsesRequest req)
    {
        var list = new List<OaiMessage>();
        if (!string.IsNullOrEmpty(req.Instructions)) list.Add(new OaiMessage("system", Str(req.Instructions)));
        if (req.Input is { ValueKind: JsonValueKind.String } s) list.Add(new OaiMessage("user", Str(s.GetString() ?? "")));
        else if (req.Input is { ValueKind: JsonValueKind.Array } items)
        {
            List<OaiToolCall>? pendingCalls = null;
            void FlushCalls()
            {
                if (pendingCalls is null) return;
                list.Add(new OaiMessage("assistant", Str(""), ToolCalls: pendingCalls.ToArray()));
                pendingCalls = null;
            }
            foreach (var item in items.EnumerateArray())
            {
                string type = item.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()! : "message";
                switch (type)
                {
                    case "function_call":
                        (pendingCalls ??= []).Add(new OaiToolCall(
                            item.TryGetProperty("call_id", out var cid) ? cid.GetString() ?? "" : "",
                            "function",
                            new OaiToolCallFunction(item.TryGetProperty("name", out var n) ? n.GetString() : null,
                                item.TryGetProperty("arguments", out var a) && a.ValueKind == JsonValueKind.String ? a.GetString() ?? "{}" : "{}")));
                        break;
                    case "function_call_output":
                        FlushCalls();
                        string output = item.TryGetProperty("output", out var o)
                            ? o.ValueKind == JsonValueKind.String ? o.GetString() ?? "" : o.GetRawText() : "";
                        list.Add(new OaiMessage("tool", Str(output),
                            ToolCallId: item.TryGetProperty("call_id", out var oc) ? oc.GetString() : null));
                        break;
                    case "reasoning":
                        break;
                    default:
                        FlushCalls();
                        string role = item.TryGetProperty("role", out var r) && r.ValueKind == JsonValueKind.String ? r.GetString()! : "user";
                        if (role == "developer") role = "system";
                        list.Add(new OaiMessage(role, Str(TextOf(item))));
                        break;
                }
            }
            FlushCalls();
        }
        return list.ToArray();
    }

    private static string TextOf(JsonElement item)
    {
        if (!item.TryGetProperty("content", out var content)) return "";
        if (content.ValueKind == JsonValueKind.String) return content.GetString() ?? "";
        if (content.ValueKind != JsonValueKind.Array) return "";
        var sb = new StringBuilder();
        foreach (var part in content.EnumerateArray())
            if (part.ValueKind == JsonValueKind.Object && part.TryGetProperty("text", out var tx) && tx.ValueKind == JsonValueKind.String)
                sb.Append(tx.GetString());
        return sb.ToString();
    }

    private static JsonElement Str(string s) => JsonSerializer.SerializeToElement(s, OpenTailStingrayJsonContext.Default.String);
}
