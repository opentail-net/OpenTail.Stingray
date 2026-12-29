using OpenTail.Stingray.Server;
using OpenTail.Stingray.Server.Collections;
using OpenTail.Stingray.Server.SavedCaches;

namespace OpenTail.Stingray.Server.Endpoints;

public static class OpenAiEndpoints
{
    public static IEndpointRouteBuilder MapOpenAiEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/v1/chat/completions", HandleChatCompletion).WithConcurrencyLimit();
        app.MapGet("/v1/models", HandleListModels);
        return app;
    }

    /// <summary>The longest a chat request waits for the startup load of saved caches before it goes ahead anyway.</summary>
    internal static readonly TimeSpan CacheAutoLoadWait = TimeSpan.FromMinutes(10);

    private static async Task HandleChatCompletion(
        HttpContext ctx,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        ChatCompletionRequest? req;
        try
        {
            req = await JsonRequestReader.ReadAsync(ctx, OpenTailStingrayJsonContext.Default.ChatCompletionRequest);
        }
        catch (JsonException ex)
        {
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", ex.Message),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }
        catch (Microsoft.AspNetCore.Http.BadHttpRequestException ex)
        {
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", ex.Message),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }

        if (req is null || req.Messages is null || req.Messages.Length == 0)
        {
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", "messages array is required"),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }
        if (RequestParameterValidation.ValidateOpenAi(req) is { } invalid)
        {
            await WriteBadRequestAsync(ctx, invalid);
            return;
        }
        req = ApplySkills(req);

        // A collection (features plan 5.3): the nearest chunks to the last user message go into the prompt before the
        // tool loop and the ordinary path, so both see them. An error is answered here, and nothing else runs.
        if (req.StingrayCollection is not null)
        {
            ChatCompletionRequest? withExcerpts = await CollectionChat.AddExcerptsAsync(
                ctx, req, ctx.RequestServices.GetRequiredService<CollectionStore>(), ctx.RequestServices.GetRequiredService<ICollectionEncoders>());
            if (withExcerpts is null) return;
            req = withExcerpts;
        }

        // A saved document cache that is still loading is not in the engine yet: a question sent now would re-read its document
        // (about 30 minutes at 63k tokens). Wait for the startup load, bounded so a stuck load cannot hold requests forever.
        await ctx.RequestServices.GetRequiredService<SavedCacheStore>().WaitForAutoLoadAsync(CacheAutoLoadWait, ctx.RequestAborted);

        // Server-side tools (MCP): a request that opts in runs the tool loop, which calls
        // ExecuteChatAsync once per model turn and answers with the final turn only. Every other
        // request goes straight through ExecuteChatAsync, exactly as before.
        if (await ServerToolLoop.TryRunAsync(ctx, req, inferenceService, metrics, options))
            return;
        await ExecuteChatAsync(ctx, req, inferenceService, metrics, options);
    }

    /// <summary>
    /// One chat turn: model resolution, template rendering, sampling, then the streaming or non-streaming
    /// response. Split out of <see cref="HandleChatCompletion"/> so the server-tool loop can run it again with
    /// a modified request, without reading the body a second time.
    /// </summary>
    internal static async Task ExecuteChatAsync(
        HttpContext ctx,
        ChatCompletionRequest req,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        var opts = options.Value;

        // docs/032 Phase 7: resolve + acquire the requested model — but ONLY in multi-model mode.
        // Single-model mode keeps resolving IInferenceEngine/ChatTemplateRenderer directly from DI,
        // exactly as before Phase 7 existed: many tests (and real deployments) replace
        // IInferenceEngine directly (services.AddSingleton<IInferenceEngine>(fake)), bypassing
        // IModelRuntimeManager's loader entirely — routing everything through
        // IInferenceService.AcquireAsync unconditionally would silently stop honouring that
        // replacement and instead try to cold-load a real GGUF via the manager's own loader.
        IInferenceEngine engine;
        ChatTemplateRenderer chatTemplate;
        ModelRuntimeHandle? handle = null;
        if (inferenceService.IsMultiModel)
        {
            ModelId modelId;
            try
            {
                modelId = inferenceService.ResolveModel(req.Model);
            }
            catch (ModelNotFoundException ex)
            {
                ctx.Response.StatusCode = 404;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", ex.Message),
                        OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }

            try
            {
                handle = await inferenceService.AcquireAsync(modelId, ctx.RequestAborted);
            }
            catch (InsufficientResourcesException ex)
            {
                ctx.Response.StatusCode = 503;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse("server_error", ex.Message),
                        OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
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
            // A fresh renderer per request (not the DI ChatTemplateRenderer singleton, which is
            // only ever configured for the single-model path) — cheap, stateless-after-construction,
            // and required for correctness under concurrent requests to different models: reusing
            // one shared mutable renderer across concurrent Model A / Model B requests would race.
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

        // When enable_thinking is absent the default depends on the model family — Gemma 4
        // defaults reasoning off (see ChatTemplateRenderer.ModelDefaultsThinkingOff) while ChatML
        // models default on; an explicit flag always wins. Server-level DisableThinking
        // (STINGRAY_NO_THINKING) forces reasoning off regardless — for agentic clients that never
        // send the per-request flag.
        // Schema requests default to thinking off. Explicit thinking may use a prompt-primed reasoning block.
        bool schemaOutput = req.ResponseFormat?.Type == "json_schema";
        bool schemaWithThinking = schemaOutput && ThinkingAskedFor(req);
        bool enableThinking = ResolveThinking(req, chatTemplate, opts, out var templateVars, schemaOutput && !schemaWithThinking);

        // preserve_thinking (per-request) or STINGRAY_PRESERVE_THINKING (server-wide) keeps prior
        // assistant turns' reasoning in the rendered history instead of the default
        // ChatTemplate.ScrubAssistantThinking strip — see OpenTailStingrayServerOptions.PreserveThinking.
        // Server-level DisableThinking still wins: an operator who has decided this deployment never
        // exposes <think> content to the model shouldn't have historical reasoning re-injected either.
        bool preserveThinking = (req.PreserveThinking ?? options.Value.PreserveThinking)
                                && !options.Value.DisableThinking;
        var adapter = chatTemplate.ToolCallAdapter;

        // Tool-aware rendering: if either tool definitions or a history-side
        // tool_call / tool message is present, route through the rich-message path
        // so the chat template can inject the tool schema and replay prior calls.
        bool toolsActive = req.Tools is { Length: > 0 } || HasToolMessages(req.Messages)
            // A template that renders reasoning_content itself needs the rich messages to receive it.
            || (chatTemplate.ReadsReasoningContent && req.Messages is { } rm && rm.Any(m => m.ReasoningContent is { Length: > 0 }));
        string prompt;
        // Issue #102: render a history-only canonical view of the same messages so the
        // engine can snapshot at the chat-history boundary instead of after the inline
        // <think> injection. The next turn's generating prompt starts with this exact
        // canonical render plus the scrubbed assistant content + new user turn, so
        // storing it as the snapshot anchor is what makes prefix reuse possible across
        // multi-turn agentic loops.
        string? canonicalHistoryPrefix;
        // Image content parts (issue #253) collected (base64 → bytes) and replaced by the
        // model's <|image|> placeholder; the engine splices each image's soft tokens at it.
        var images = new List<byte[]>();
        var videos = new List<OpenTail.Stingray.Engine.QwenVideoInput>();
        var audio = new List<float[]>();
        // Muse templates escape control tokens in text. Use request-local plain-text
        // markers for actual media parts, then restore them after rendering.
        MusePromptMarkers? museMarkers = engine.SupportsImageInput &&
            ArchitectureRegistry.Find(chatTemplate.Architecture)?.ImageProjector == ImageProjectorKind.MuseGlimmer
            ? new MusePromptMarkers() : null;
        try
        {
            if (toolsActive)
            {
                var (richMessages, tools) = BuildRichMessageList(req, adapter, images, videos, preserveThinking, audio: audio, lfm3Video: engine.UsesLfm3VideoInput, museVideo: engine.UsesMuseVideoInput, museMarkers: museMarkers,
                    nativeReasoning: chatTemplate.ReadsReasoningContent && !options.Value.DisableThinking,
                    objectArguments: chatTemplate.RequiresObjectArguments);
                prompt = chatTemplate.Format(richMessages, enableThinking, tools, templateVars: templateVars);
                canonicalHistoryPrefix = chatTemplate.Format(richMessages, enableThinking, tools, addGenerationPrompt: false, templateVars: templateVars);
            }
            else
            {
                var messages = BuildMessageList(req.Messages!, req.ResponseFormat?.Type, images, videos, preserveThinking, audio, engine.UsesLfm3VideoInput, engine.UsesMuseVideoInput, museMarkers);
                prompt = chatTemplate.Format(messages, enableThinking, templateVars: templateVars);
                canonicalHistoryPrefix = chatTemplate.Format(messages, enableThinking, addGenerationPrompt: false, templateVars: templateVars);
            }
        }
        catch (ChatTemplateException ex)
        {
            // The template rejected the message list itself — e.g. Mistral's v3 template refuses a
            // history whose roles don't alternate. That's the caller's input, not a server fault,
            // so answer 400 with the template's own message instead of letting it escape to
            // Kestrel as a bodyless 500 the client can't diagnose.
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", ex.Message),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }
        catch (ImageContentException ex)
        {
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", ex.Message),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }

        if (museMarkers is not null)
        {
            prompt = museMarkers.Restore(prompt);
            if (canonicalHistoryPrefix is not null)
                canonicalHistoryPrefix = museMarkers.Restore(canonicalHistoryPrefix);
        }

        if (audio.Count > 0 && (!engine.SupportsAudioInput || videos.Count > 0))
        {
            await WriteBadRequestAsync(ctx, "This model or request does not support audio input.");
            return;
        }

        if (videos.Count > 0 && (images.Count > 0 || audio.Count > 0))
        {
            await WriteBadRequestAsync(ctx, "Video cannot be combined with separate image or audio parts in one request.");
            return;
        }

        if (videos.Count > 0 && !engine.SupportsVideoInput)
        {
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(JsonSerializer.Serialize(
                new ErrorResponse("invalid_request_error", "This model is not configured for video input."),
                OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }

        if (images.Count > 0 && !engine.SupportsImageInput)
        {
            ctx.Response.StatusCode = 400;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_request_error",
                        "This model is not configured for image input. Start the server with a Gemma 4 model and " +
                        "STINGRAY_MMPROJ pointing at its gemma4uv mmproj, on a CPU (NGpuLayers=0) or full-CUDA " +
                        "backend (NGpuLayers=-1 with every layer fitting VRAM)."),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }

        // Safety: only forward the canonical hint when it's a string-prefix of the generating
        // prompt. A non-Jinja fallback that diverges, or an exotic template that interleaves
        // generation prep mid-history, would fail the engine's token-prefix check too — but
        // skipping the hint here saves a tokenizer call on the engine side and keeps the path
        // identical to legacy when the template doesn't fit the assumption.
        if (canonicalHistoryPrefix is not null && !prompt.StartsWith(canonicalHistoryPrefix, StringComparison.Ordinal))
            canonicalHistoryPrefix = null;

        // Parse logit_bias: OpenAI sends {"tokenId": biasValue} with string keys
        IReadOnlyDictionary<int, float>? logitBias = null;
        if (req.LogitBias is { Count: > 0 })
        {
            var d = new Dictionary<int, float>(req.LogitBias.Count);
            foreach (var (k, v) in req.LogitBias)
                if (int.TryParse(k, out int id)) d[id] = v;
            if (d.Count > 0) logitBias = d;
        }

        var sp = SamplingParamsBuilder.Build(opts,
            temperature: req.Temperature,
            topP:        req.TopP,
            topK:        req.TopK,
            maxTokens:   req.MaxCompletionTokens ?? req.MaxTokens,
            maxThinking: req.MaxThinkingTokens,
            presencePenalty: req.PresencePenalty,
            frequencyPenalty: req.FrequencyPenalty,
            logitBias:   logitBias,
            thinkingDisabled: !enableThinking,
            seed:        req.Seed,
            keepAnswerRoom: chatTemplate.ThinkingLeavesAnswerRoom);

        if (ctx.Items.TryGetValue(CollectionChat.CopyDocumentsItemKey, out var copyDocs)
            && copyDocs is IReadOnlyList<string> documents)
            sp = sp with { CopyDraftDocuments = documents };

        // Tool-active agentic turn: add the model family's tool-boundary stop (Gemma 4:
        // <|tool_response>) so generation halts the instant the tool calls finish rather than
        // running on into a hallucinated trailing turn. Additive — keeps the EOG set (issue #304).
        if (toolsActive && chatTemplate.ToolBoundaryStopTokenIds is { Count: > 0 } toolStops)
            sp = sp with { AdditionalStopTokenIds = [.. toolStops] };

        // Schema/grammar-constrained tool-argument decoding (issue #374): opt-in, and skipped when
        // the client forces no tool use (tool_choice:"none"). Restricts the sampler to tokens that
        // keep the arguments schema-conformant in the model's native call syntax.
        //
        // Every tool_choice form is honoured, and any form that CANNOT be honoured fails loud:
        //   "none"                          -> bans the open marker, so no call can start (the
        //                                      tools stay in the prompt, as OpenAI keeps them visible)
        //   "auto" / absent                 -> the default path
        //   {"type":"function", name: "X"}  -> forces a call to X, as OpenAI and llama.cpp do: the
        //                                      open marker is forced (as for "required") and the
        //                                      argument grammar is built for X alone, so no other
        //                                      name can follow. Only X counts as declared when the
        //                                      call is checked, so any other name is an error.
        //   "required"                      -> forces the open marker as the first token (below),
        //                                      composed with the argument grammar
        //
        // "required" needs a different mechanism from the others: the argument constraints only arm
        // once the model has already emitted its open marker and never compel one, so forcing takes
        // a dedicated ForcedToolCallConstraint that masks the vocabulary down to that marker. Not
        // every model can be forced — the marker has to be a single vocabulary token — and there is
        // no safe fallback, because generating unforced would hand prose back to a client that asked
        // for a guaranteed call with no way to tell the difference. So each precondition below
        // returns 400 rather than degrading quietly.
        string? forcedToolName = GetToolChoiceFunctionName(req.ToolChoice);
        if (forcedToolName is not null &&
            (req.Tools is null || !req.Tools.Any(t =>
                string.Equals(t.Function?.Name, forcedToolName, StringComparison.Ordinal))))
        {
            await WriteBadRequestAsync(ctx,
                $"tool_choice names function '{forcedToolName}', which is not present in tools.");
            return;
        }

        ITokenConstraint? forcedCallConstraint = null;
        if (IsToolChoiceRequired(req.ToolChoice) || forcedToolName is not null)
        {
            if (req.Tools is not { Length: > 0 })
            {
                await WriteBadRequestAsync(ctx,
                    "tool_choice \"required\" needs at least one tool in \"tools\".");
                return;
            }

            // Deliberately NOT gated on the ToolGrammar option. That option decides whether argument
            // SHAPES are constrained by default across the server, and defaults off so ordinary
            // decoding stays byte-identical to unconstrained. "required" is the opposite situation:
            // a per-request, explicit client demand to be constrained. Gating it would make a
            // default-configured server 400 a standard OpenAI request, which is a worse failure than
            // the one this whole block exists to remove.
            forcedCallConstraint = chatTemplate.BuildForcedToolCallConstraint(prompt, forcedToolName);
            // A named choice on a family that cannot be forced keeps its earlier meaning (the grammar
            // narrows the names, and only the named tool passes the check) rather than failing.
            if (forcedCallConstraint is null && forcedToolName is null)
            {
                await WriteBadRequestAsync(ctx,
                    "tool_choice \"required\" cannot be honoured for the loaded model: its tool-call " +
                    "open marker is not a single vocabulary token, so a call cannot be forced. Use " +
                    "\"auto\" (the default), or name a specific function with " +
                    "{\"type\":\"function\",\"function\":{\"name\":\"...\"}}.");
                return;
            }
        }

        // The tools a call may name: only the forced one when tool_choice names a function. Calls
        // are checked against this set, so a call to any other tool is an invalid_tool_call error.
        OaiTool[]? callableTools = forcedToolName is null || req.Tools is null
            ? req.Tools
            : req.Tools.Where(t => string.Equals(t.Function?.Name, forcedToolName, StringComparison.Ordinal)).ToArray();

        ITokenConstraint? toolConstraint = null;
        if (toolsActive && req.Tools is { Length: > 0 } && IsToolChoiceNone(req.ToolChoice))
        {
            // Null when the family has no single-token open marker; the turn is then unconstrained.
            toolConstraint = chatTemplate.BuildNoToolCallConstraint();
        }
        else if (toolsActive && callableTools is { Length: > 0 }
                 && (ToolGrammarHelper.Enabled(opts) || forcedToolName is not null))
        {
            // A named tool_choice narrows the set handed to the grammar. The constraint already
            // permits only the names it is given, so filtering here IS the enforcement — no
            // separate mechanism, and no way for the model to call a tool that was excluded.
            // Built for a named choice even with ToolGrammar off, for the reason "required" is.
            var schemas = ToolGrammarHelper.ToSchemas(
                callableTools.Select(t => (t.Function?.Name, t.Function?.Parameters)));
            toolConstraint = chatTemplate.BuildToolArgumentConstraint(schemas);
        }

        // Force first, then shape: the forced constraint permits only the open marker until it has
        // been emitted and then goes inert, at which point the argument grammar arms on that same
        // marker and takes over. Composing them is what makes "required" mean a WELL-FORMED call
        // rather than merely a call that started. The forced constraint stands alone when the
        // argument grammar is inert (e.g. no tool has a constrainable schema) — the guarantee the
        // client asked for is that a call begins, and that part never depends on the schemas.
        if (forcedCallConstraint is not null)
            toolConstraint = TokenConstraints.Combine(forcedCallConstraint, toolConstraint);

        // Whole-turn JSON-Schema-constrained output (issue #423 follow-up): the OpenTail.Stingray
        // analogue of OpenAI/llama.cpp's response_format:json_schema (and llama.cpp's flat
        // json_object.schema extension). An explicit schema request is a hard requirement, so
        // failures return 400 rather than silently generating unconstrained output.
        ITokenConstraint? jsonSchemaConstraint = null;
        JsonElement? requestedSchema = null;
        // Ordered-properties opt-in (issue #425): honored wherever the client put it -- nested on
        // the json_schema envelope or flat on response_format -- so the flag never silently no-ops
        // based on which response_format shape carries it.
        bool schemaOrdered = req.ResponseFormat?.Ordered == true
                          || req.ResponseFormat?.JsonSchema?.Ordered == true;
        if (req.ResponseFormat?.Type == "json_schema")
        {
            // Unlike "json_object" (below), a schema is REQUIRED here -- the client explicitly asked
            // for schema-constrained output, so a missing json_schema.schema is a client error, not a
            // silent no-op (issue #423 follow-up: an explicit schema request is a hard requirement).
            if (req.ResponseFormat.JsonSchema?.Schema is { } s)
                requestedSchema = s;
            else
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse("invalid_request_error",
                            "response_format.type is \"json_schema\" but no json_schema.schema was provided."),
                        OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }
        }
        else if (req.ResponseFormat?.Type == "json_object")
        {
            // llama.cpp's flat extension: an optional schema alongside the plain "valid JSON" request.
            // Absent here just means "valid JSON, no shape enforced" -- the pre-existing behavior.
            requestedSchema = req.ResponseFormat.Schema;
        }
        if (requestedSchema is { } schemaElement)
        {
            if (chatTemplate.Grammar is not { } vocab)
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse("invalid_request_error",
                            "response_format.json_schema requires a loaded model vocabulary, which isn't available for this engine."),
                        OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }
            try
            {
                var schemaObject = ToolSchema.FromOpenAiFunction("_", schemaElement).Arguments;
                jsonSchemaConstraint = new JsonSchemaOutputConstraint(vocab, schemaObject, schemaOrdered);
            }
            catch (ArgumentException ex)
            {
                ctx.Response.StatusCode = 400;
                ctx.Response.ContentType = "application/json";
                await ctx.Response.WriteAsync(
                    JsonSerializer.Serialize(new ErrorResponse("invalid_request_error",
                            $"response_format.json_schema could not be compiled: {ex.Message}"),
                        OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
                return;
            }
        }

        // A forced tool call and whole-turn schema output both claim the FIRST generated token — one
        // demands the tool-call open marker, the other JSON — so their intersection is empty. That
        // does not surface as an error downstream: a fully masked vocabulary makes Sampler.Softmax
        // fall back to uniform and Greedy to the raw logits, so the turn would come back
        // unconstrained and satisfy neither request, silently. The contradiction is in the request,
        // so refuse it here.
        if (forcedCallConstraint is not null && jsonSchemaConstraint is not null)
        {
            await WriteBadRequestAsync(ctx,
                "tool_choice \"required\" cannot be combined with schema-constrained response_format: " +
                "one requires the response to begin a tool call, the other requires it to be JSON. " +
                "Ask for one or the other.");
            return;
        }

        if (schemaWithThinking && enableThinking && jsonSchemaConstraint is not null)
        {
            jsonSchemaConstraint = chatTemplate.AfterReasoning(prompt, jsonSchemaConstraint);
            if (jsonSchemaConstraint is null)
            {
                await WriteBadRequestAsync(ctx, "This chat template cannot open a reasoning block before json_schema output.");
                return;
            }
        }
        // Caller-supplied whole-turn output constraint (issue #423): independent of tool schemas,
        // AND-composed with the tool-argument and json-schema constraints above rather than one
        // overriding the others.
        var outputConstraint = opts.OutputConstraintFactory?.Invoke(ctx.RequestServices);
        if (TokenConstraints.Combine(outputConstraint, jsonSchemaConstraint, toolConstraint) is { } constraint)
            sp = sp with { Constraint = constraint };

        var requestId = $"chatcmpl-{Guid.NewGuid():N}";
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

        RequestParameterValidation.ParseOpenAiStops(req.Stop, out string[]? stops);   // already validated above
        if (req.Stream == true)
        {
            // A28: refuse an over-long prompt before HandleStreaming writes the 200 SSE header, which is the first write.
            try { engine.CheckPromptFitsContext(prompt); }
            catch (ContextLimitExceededException ex)
            {
                await WriteContextLimitAsync(ctx, ex);
                return;
            }
            await HandleStreaming(ctx, engine, metrics, adapter, toolsActive, prompt, canonicalHistoryPrefix, images, videos, sp, requestId, created, stops, req.StreamOptions?.IncludeUsage == true, callableTools, opts.StreamToolArguments, audio);
        }
        else
        {
            await HandleNonStreaming(ctx, engine, metrics, adapter, toolsActive, prompt, canonicalHistoryPrefix, images, videos, sp, requestId, created, req.OpentailTiming == true, stops, callableTools, audio);
        }
    }

    private static async Task HandleNonStreaming(
        HttpContext ctx, IInferenceEngine engine, ServerMetrics metrics, IToolCallAdapter adapter,
        bool toolsActive, string prompt, string? canonicalHistoryPrefix, IReadOnlyList<byte[]> images, IReadOnlyList<OpenTail.Stingray.Engine.QwenVideoInput> videos, SamplingParams sp, string requestId, long created,
        bool includeTiming = false, string[]? stops = null, OaiTool[]? declaredTools = null, IReadOnlyList<float[]>? audio = null)
    {
        using var timing = metrics.BeginServingRequest("openai.chat_completions", engine.ModelId, ctx.RequestAborted);
        var stopMatch = new StopSequenceMatch();
        var textSb = new StringBuilder();
        var reasoningSb = new StringBuilder();
        int textTokens = 0;
        int reasoningTokens = 0;
        int promptTokens = 0;
        bool truncatedByMaxTokens = false;

        try
        {
            await foreach (var c in StopSequences.Apply(stops, ct => ImageContent.GenerateMedia(engine, prompt, canonicalHistoryPrefix, images, videos, sp, ct, audio), stopMatch, ctx.RequestAborted))
            {
                if (c.Kind == GenerateChunkKind.Usage)
                {
                    timing.MarkAdmitted();
                    promptTokens = c.PromptTokens;
                }
                else if (c.Kind == GenerateChunkKind.Stop)
                {
                    timing.EngineStats = c.Stats;
                    truncatedByMaxTokens = c.TruncatedByMaxTokens;
                }
                else if (c.Kind == GenerateChunkKind.Thinking)
                {
                    timing.MarkFirstToken();
                    reasoningSb.Append(c.Text);
                    reasoningTokens++;
                }
                else
                {
                    timing.MarkFirstToken();
                    textSb.Append(c.Text);
                    textTokens++;
                }
            }
        }
        catch (ContextLimitExceededException ex)
        {
            await WriteContextLimitAsync(ctx, ex);
            return;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // For example an image-count mismatch from a user-typed <|image|>, or a full engine queue.
            await GenerationFailure.WriteAsync(ctx, ex);
            return;
        }
        timing.MarkGenerationComplete();

        int completionTokens = textTokens + reasoningTokens;
        timing.SetOutputTokens(completionTokens);
        metrics.RecordTokens(completionTokens);

        var rawText = textSb.ToString();
        IReadOnlyList<ParsedToolCall> parsedCalls;
        string plainText;
        bool truncatedCall = false;
        if (toolsActive)
        {
            var pr = adapter.Parse(rawText);
            plainText = pr.PlainText;
            parsedCalls = ToolCallValidation.Coerce(pr.Calls, declaredTools);
            truncatedCall = pr.Truncated;
        }
        else
        {
            // No tools declared on this request → don't try to interpret the output as
            // structured calls. Surfaces raw text identically to the pre-tools behaviour.
            plainText = rawText;
            parsedCalls = [];
        }

        if (parsedCalls.Count > 0 && ToolCallValidation.Errors(parsedCalls, declaredTools) is { Count: > 0 } errors)
        {
            // Owner decision D3: an invalid call is an error, not a tool call.
            ctx.Response.StatusCode = 422;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync(
                JsonSerializer.Serialize(new ErrorResponse("invalid_tool_call", string.Join("; ", errors)),
                    OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
            return;
        }

        OaiToolCall[]? toolCalls = null;
        string? content = plainText;
        if (parsedCalls.Count > 0)
        {
            toolCalls = parsedCalls
                .Select(c => new OaiToolCall(
                    Id: $"call_{Guid.NewGuid():N}",
                    Type: "function",
                    Function: new OaiToolCallFunction(c.Name, JinjaChatTemplate.SerializeToJson(c.Arguments))))
                .ToArray();
            // OpenAI returns content: null when a tool_calls array is present and there
            // was no accompanying text; an empty string would be a wire-shape mismatch.
            if (plainText.Length == 0) content = null;
        }
        // truncatedCall: model hit max_tokens / EOS inside an unterminated tool call — the
        // partial was surfaced as content by Parse, so report length instead of tool_calls.
        // truncatedByMaxTokens: no tool call in progress, but the budget was exhausted on
        // plain text/thinking. Mirrors the streaming path.
        string finishReason = DetermineFinishReason(parsedCalls.Count > 0, truncatedCall, truncatedByMaxTokens);

        var message = new OaiAssistantMessage(
            "assistant",
            content,
            reasoningSb.Length > 0 ? reasoningSb.ToString() : null,
            toolCalls);
        var usage = new ChatUsage(
            promptTokens, completionTokens, promptTokens + completionTokens,
            reasoningTokens > 0 ? new CompletionTokensDetails(reasoningTokens) : null,
            PromptTokensDetails.From(timing.EngineStats));

        var response = new ChatCompletionResponse(
            requestId, "chat.completion", created, engine.ModelId,
            [new CompletionChoice(0, message, finishReason)],
            usage,
            includeTiming ? OpenTailResponseTiming.From(timing) : null,
            StingraySources: CollectionChat.SourcesFrom(ctx));

        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(response, OpenTailStingrayJsonContext.Default.ChatCompletionResponse),
            ctx.RequestAborted);
    }

    private static async Task HandleStreaming(
        HttpContext ctx, IInferenceEngine engine, ServerMetrics metrics, IToolCallAdapter adapter,
        bool toolsActive, string prompt, string? canonicalHistoryPrefix, IReadOnlyList<byte[]> images, IReadOnlyList<OpenTail.Stingray.Engine.QwenVideoInput> videos, SamplingParams sp, string requestId, long created, string[]? stops = null, bool includeUsage = false, OaiTool[]? declaredTools = null,
        bool streamToolArguments = false, IReadOnlyList<float[]>? audio = null)
    {
        using var timing = metrics.BeginServingRequest("openai.chat_completions", engine.ModelId, ctx.RequestAborted);
        var stopMatch = new StopSequenceMatch();
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers.CacheControl = "no-cache";
        ctx.Response.Headers.Connection = "keep-alive";

        // First chunk: role delta
        var firstChunk = new ChatCompletionChunk(
            requestId, "chat.completion.chunk", created, engine.ModelId,
            [new ChunkChoice(0, new ChunkDelta("assistant", null), null)]);
        await WriteEvent(ctx.Response, JsonSerializer.Serialize(firstChunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));

        int maxOpenLen = adapter.MaxOpenTagLength;
        bool inToolCall = false;
        int toolCallContentStart = -1;
        var toolCallBuf = new StringBuilder();
        string pendingText = "";
        int toolCallIndex = 0;       // monotonic index into delta.tool_calls
        bool hasToolCalls = false;
        bool invalidToolCall = false;
        Exception? failure = null;
        long tokenCount = 0;
        int streamPromptTokens = 0;

        // Streamed tool-call arguments (the StreamToolArguments option): the call's name and id go
        // out as soon as <function=NAME> is read, then argument text as it becomes certain. The
        // whole call is still parsed and validated when it closes; see FinishStreamedToolCall.
        var argSchemas = streamToolArguments && declaredTools is { Length: > 0 }
            ? ToolGrammarHelper.ToSchemas(declaredTools.Select(t => (t.Function?.Name, t.Function?.Parameters)))
            : null;
        XmlToolCallArgumentStreamer? argStreamer = null;
        bool argCallOpen = false;

        async Task WriteToolCallDelta(OaiToolCallDelta delta)
        {
            var chunk = new ChatCompletionChunk(
                requestId, "chat.completion.chunk", created, engine.ModelId,
                [new ChunkChoice(0, new ChunkDelta(null, null, null, [delta]), null)]);
            await WriteEvent(ctx.Response, JsonSerializer.Serialize(chunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));
        }

        async Task WriteToolCallError(string message)
        {
            // Owner decision D3: the status is already 200 here, so an invalid call becomes an error event.
            invalidToolCall = true;
            await WriteEvent(ctx.Response, JsonSerializer.Serialize(
                new ErrorResponse("invalid_tool_call", message),
                OpenTailStingrayJsonContext.Default.ErrorResponse));
        }

        async Task StreamToolArgumentsSoFar(string blockSoFar)
        {
            if (argStreamer is null || invalidToolCall) return;
            string piece = argStreamer.Update(blockSoFar);
            if (!argCallOpen)
            {
                if (argStreamer.Name is not { } name) { if (argStreamer.Stopped) argStreamer = null; return; }
                // Only a declared tool streams; anything else is left to the whole-call path, which
                // reports it as invalid without having sent part of it.
                if (argSchemas is null || !argSchemas.Exists(t => t.Name == name)) { argStreamer = null; return; }
                argCallOpen = true;
                hasToolCalls = true;
                await WriteToolCallDelta(new OaiToolCallDelta(toolCallIndex, $"call_{Guid.NewGuid():N}", "function",
                    new OaiToolCallFunction(name, "")));
            }
            if (piece.Length > 0)
                await WriteToolCallDelta(new OaiToolCallDelta(toolCallIndex, null, null, new OaiToolCallFunction(null, piece)));
        }

        async Task FinishStreamedToolCall(string blockContent)
        {
            var streamer = argStreamer!;
            argStreamer = null;
            argCallOpen = false;
            var calls = ToolCallValidation.Coerce(adapter.ParseBlock(blockContent), declaredTools);
            if (calls.Count != 1) { await WriteToolCallError("the streamed tool call could not be parsed"); return; }
            if (ToolCallValidation.Errors(calls, declaredTools) is { Count: > 0 } errors) { await WriteToolCallError(string.Join("; ", errors)); return; }
            if (streamer.Finish(calls[0]) is not { } rest) { await WriteToolCallError("the streamed tool-call arguments did not match the parsed call"); return; }
            if (rest.Length > 0)
                await WriteToolCallDelta(new OaiToolCallDelta(toolCallIndex, null, null, new OaiToolCallFunction(null, rest)));
            toolCallIndex++;
        }

        async Task WriteContentDelta(string text)
        {
            if (text.Length == 0) return;
            // OpenAI's wire shape carries the assistant's intent in tool_calls once a call has
            // been emitted; any trailing plain text is model control noise (e.g. Gemma's
            // <|tool_response> turn marker) and must not leak as a content delta (issue #150).
            // Preamble before the first call is unaffected (hasToolCalls is still false then).
            // After an invalid call the stream's output is over (owner decision D3): nothing more reaches the client.
            if (hasToolCalls || invalidToolCall) return;
            var chunk = new ChatCompletionChunk(
                requestId, "chat.completion.chunk", created, engine.ModelId,
                [new ChunkChoice(0, new ChunkDelta(null, text), null)]);
            await WriteEvent(ctx.Response, JsonSerializer.Serialize(chunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));
        }

        async Task EmitToolCallsFromBlock(string blockContent)
        {
            if (invalidToolCall) return;
            var calls = ToolCallValidation.Coerce(adapter.ParseBlock(blockContent), declaredTools);
            if (calls.Count > 0 && ToolCallValidation.Errors(calls, declaredTools) is { Count: > 0 } errors)
            {
                await WriteToolCallError(string.Join("; ", errors));
                return;
            }
            foreach (var tc in calls)
            {
                hasToolCalls = true;
                await WriteToolCallDelta(new OaiToolCallDelta(
                    Index: toolCallIndex,
                    Id: $"call_{Guid.NewGuid():N}",
                    Type: "function",
                    Function: new OaiToolCallFunction(tc.Name, JinjaChatTemplate.SerializeToJson(tc.Arguments))));
                toolCallIndex++;
            }
        }

        async Task ProcessTextChunk(string chunk)
        {
            if (inToolCall)
            {
                toolCallBuf.Append(chunk);
                string buf = toolCallBuf.ToString();
                int closeIdx = adapter.FindCloseMarker(buf, toolCallContentStart, out int afterClose);
                if (closeIdx >= 0)
                {
                    string block = buf[toolCallContentStart..closeIdx];
                    string remaining = buf[afterClose..];
                    toolCallBuf.Clear();
                    toolCallContentStart = -1;
                    inToolCall = false;
                    if (argCallOpen) await FinishStreamedToolCall(block);
                    else await EmitToolCallsFromBlock(block);
                    argStreamer = null;
                    if (remaining.Length > 0 && !invalidToolCall)
                        await ProcessTextChunk(remaining);
                }
                else
                {
                    await StreamToolArgumentsSoFar(buf[toolCallContentStart..]);
                }
                return;
            }

            pendingText += chunk;
            int openIdx = adapter.FindOpenMarker(pendingText, 0, out int contentStart);
            if (openIdx >= 0)
            {
                if (openIdx > 0)
                    await WriteContentDelta(pendingText[..openIdx]);

                inToolCall = true;
                toolCallBuf.Clear();
                toolCallBuf.Append(pendingText, contentStart, pendingText.Length - contentStart);
                toolCallContentStart = 0;
                pendingText = "";
                argStreamer = argSchemas is not null && !invalidToolCall
                    ? new XmlToolCallArgumentStreamer(n => argSchemas.Find(t => t.Name == n))
                    : null;

                if (toolCallBuf.Length > 0)
                    await ProcessTextChunk("");
                return;
            }

            int safeLen = Math.Max(0, pendingText.Length - (maxOpenLen - 1));
            if (safeLen > 0)
            {
                await WriteContentDelta(pendingText[..safeLen]);
                pendingText = pendingText[safeLen..];
            }
        }

        bool truncatedToolCall = false;
        bool truncatedByMaxTokens = false;
        try
        {
            await foreach (var c in StopSequences.Apply(stops, ct => ImageContent.GenerateMedia(engine, prompt, canonicalHistoryPrefix, images, videos, sp, ct, audio), stopMatch, ctx.RequestAborted))
            {
                // Out-of-band usage chunk (issue #150): not a generated token and carries no
                // text. The streaming response doesn't emit a usage object (OpenAI gates that
                // behind stream_options.include_usage, unsupported here), so just skip it.
                if (c.Kind == GenerateChunkKind.Usage) { timing.MarkAdmitted(); streamPromptTokens = c.PromptTokens; continue; }
                if (c.Kind == GenerateChunkKind.Stop)
                {
                    timing.EngineStats = c.Stats;
                    truncatedByMaxTokens = c.TruncatedByMaxTokens;
                    continue;
                }
                tokenCount++;
                timing.MarkFirstToken();
                if (c.Kind == GenerateChunkKind.Thinking)
                {
                    var delta = new ChunkDelta(null, null, c.Text);
                    var chunk = new ChatCompletionChunk(
                        requestId, "chat.completion.chunk", created, engine.ModelId,
                        [new ChunkChoice(0, delta, null)]);
                    await WriteEvent(ctx.Response, JsonSerializer.Serialize(chunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));
                }
                else if (toolsActive)
                {
                    await ProcessTextChunk(c.Text);
                }
                else
                {
                    // No tools declared → skip the buffering state machine and forward each
                    // chunk as a separate content delta (clients rely on the streaming cadence).
                    await WriteContentDelta(c.Text);
                }
                if (invalidToolCall) break; // the error event ends generation
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Reported after the finally block, which first sends the text that was held back.
            failure = ex;
            GenerationFailure.LogStreamed(ctx, ex);
        }
        finally
        {
            // Flush any remaining buffered text (cannot contain a partial open marker now).
            if (!inToolCall && pendingText.Length > 0 && !invalidToolCall)
            {
                try { await WriteContentDelta(pendingText); }
                catch (OperationCanceledException) { /* client disconnected */ }
                catch (IOException) { /* response stream closed */ }
                pendingText = "";
            }

            // Stream ended mid-tool-call (model hit max_tokens / EOS before emitting the close
            // marker). Surface the buffered bytes so the client sees the truncated output rather
            // than getting an empty response, and signal length-based truncation via finish_reason.
            if (inToolCall && toolCallBuf.Length > 0)
            {
                truncatedToolCall = true;
                try { await WriteContentDelta(toolCallBuf.ToString()); }
                catch (OperationCanceledException) { /* client disconnected */ }
                catch (IOException) { /* response stream closed */ }
                toolCallBuf.Clear();
            }
        }
        // Excludes the trailing finish-reason chunk and "[DONE]" frame below — those are
        // delivery, not generation. Per-token WriteEvent calls above still happen inline with
        // enumeration, matching what a streaming client actually experiences chunk to chunk.
        if (failure is not null)
        {
            // The status is already 200, so the error is an event, with no finish_reason: a "stop" would say the answer is whole.
            await WriteEvent(ctx.Response, JsonSerializer.Serialize(
                new ErrorResponse(GenerationFailure.Describe(failure).Type, failure.Message), OpenTailStingrayJsonContext.Default.ErrorResponse));
            await ctx.Response.WriteAsync("data: [DONE]\n\n", ctx.RequestAborted);
            await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
            return;
        }
        timing.MarkGenerationComplete();

        // Final chunk with finish_reason
        // A streamed call the stream cut off (argCallOpen still set) is not a usable call: report length.
        var finishReason = DetermineFinishReason(hasToolCalls && !argCallOpen, truncatedToolCall, truncatedByMaxTokens);
        var finalChunk = new ChatCompletionChunk(
            requestId, "chat.completion.chunk", created, engine.ModelId,
            [new ChunkChoice(0, new ChunkDelta(null, null), finishReason)]);
        await WriteEvent(ctx.Response, JsonSerializer.Serialize(finalChunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));
        if (includeUsage)
        {
            int completion = (int)Math.Min(tokenCount, int.MaxValue);
            var usageChunk = new ChatCompletionChunk(
                requestId, "chat.completion.chunk", created, engine.ModelId, [],
                new ChatUsage(streamPromptTokens, completion, streamPromptTokens + completion,
                    PromptTokensDetails: PromptTokensDetails.From(timing.EngineStats)));
            await WriteEvent(ctx.Response, JsonSerializer.Serialize(usageChunk, OpenTailStingrayJsonContext.Default.ChatCompletionChunk));
        }
        await ctx.Response.WriteAsync("data: [DONE]\n\n", ctx.RequestAborted);
        await ctx.Response.Body.FlushAsync(ctx.RequestAborted);

        timing.SetOutputTokens(tokenCount);
        metrics.RecordTokens(tokenCount);
    }

    private static Task HandleListModels(HttpContext ctx, IInferenceService inferenceService)
    {
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

        // docs/032 Phase 7: multi-model deployments list every configured alias — the shape a
        // client actually needs to pick a model. Single-model mode keeps resolving IInferenceEngine
        // directly (rather than IInferenceService.AvailableModelAliases, which reports the
        // canonicalized ModelId — a different string from IInferenceEngine.ModelId's bare
        // filename) so this endpoint's output stays byte-for-byte unchanged from before Phase 7.
        ModelInfo[] models = inferenceService.IsMultiModel
            ? [.. inferenceService.AvailableModelAliases.Select(a => new ModelInfo(a, "model", created, "opentail-llm"))]
            : [new ModelInfo(ctx.RequestServices.GetRequiredService<IInferenceEngine>().ModelId, "model", created, "opentail-llm")];

        var response = new ModelsResponse("list", models);
        ctx.Response.ContentType = "application/json";
        return ctx.Response.WriteAsync(
            JsonSerializer.Serialize(response, OpenTailStingrayJsonContext.Default.ModelsResponse),
            ctx.RequestAborted);
    }

    /// <summary>
    /// Folds <see cref="ChatCompletionRequest.Skills"/> into <c>Messages</c>/<c>Tools</c> before
    /// anything else in the handler runs, so the rest of the pipeline (both
    /// <see cref="BuildMessageList"/> and <see cref="BuildRichMessageList"/>) needs no skill-aware
    /// branch of its own. A no-op when no skill is present.
    /// </summary>
    private static ChatCompletionRequest ApplySkills(ChatCompletionRequest req)
    {
        if (req.Skills is not { Length: > 0 } skills) return req;

        string instructionText = skills.JoinInstructionText();
        OaiMessage[] messages = req.Messages!;
        if (!string.IsNullOrEmpty(instructionText))
        {
            var preamble = new OaiMessage("system", JsonSerializer.SerializeToElement(instructionText));
            messages = [preamble, .. req.Messages!];
        }

        var skillTools = skills
            .SelectMany(s => s.Tools ?? [])
            .Select(t => new OaiTool("function", new OaiToolFunction(t.Name, t.Description, null)))
            .ToArray();
        OaiTool[]? tools = skillTools.Length == 0 ? req.Tools : [.. req.Tools ?? [], .. skillTools];

        return req with { Messages = messages, Tools = tools };
    }

    internal static List<(string role, string content)> BuildMessageList(
        OaiMessage[] messages, string? responseFormatType, List<byte[]> images, List<OpenTail.Stingray.Engine.QwenVideoInput> videos, bool preserveThinking, List<float[]>? audio = null, bool lfm3Video = false, bool museVideo = false, MusePromptMarkers? museMarkers = null)
    {
        var list = new List<(string, string)>(messages.Length + 1);
        if (responseFormatType == "json_object")
            list.Add(("system", "Respond with valid JSON only. Do not include any text outside the JSON object."));
        foreach (var m in messages)
        {
            var role = m.Role ?? "user";
            var content = FlattenContent(m.Content, images, videos, audio, lfm3Video, museVideo, museMarkers);
            if (role == "assistant")
                content = preserveThinking
                    ? ChatTemplate.InjectThinking(content, m.ReasoningContent)
                    : ChatTemplate.ScrubAssistantThinking(content);
            list.Add((role, content));
        }
        return list;
    }

    /// <summary>
    /// Flatten an OpenAI message <c>content</c> (a plain string, or an array of content parts)
    /// to text, decoding any <c>image_url</c> / <c>input_image</c> parts into
    /// <paramref name="images"/> (in document order) and replacing each with the model's
    /// <c>&lt;|image|&gt;</c> placeholder (issue #253). Only base64 data URLs are supported.
    /// </summary>
    private static string FlattenContent(JsonElement? contentEl, List<byte[]> images, List<OpenTail.Stingray.Engine.QwenVideoInput> videos, List<float[]>? audio, bool lfm3Video, bool museVideo, MusePromptMarkers? museMarkers)
    {
        if (contentEl is null) return "";
        var el = contentEl.Value;
        if (el.ValueKind == JsonValueKind.String) return el.GetString() ?? "";
        if (el.ValueKind != JsonValueKind.Array) return "";

        var sb = new StringBuilder();
        foreach (var part in el.EnumerateArray())
        {
            // Content parts must be objects; a bare primitive would make TryGetProperty throw
            // (it requires an object receiver), so skip non-objects rather than 500.
            if (part.ValueKind != JsonValueKind.Object) continue;
            var type = part.TryGetProperty("type", out var t) ? t.GetString() : null;
            if (type == "text")
            {
                if (part.TryGetProperty("text", out var tv))
                    sb.Append(tv.GetString());
            }
            else if (type == "input_audio")
            {
                if (audio is null) throw new ImageContentException("Audio input is unavailable on this route.");
                audio.Add(AudioContent.FromPart(part, audio));
                sb.Append(AudioContent.Placeholder);
            }
            else if (type == "video_url")
            {
                // An extension: OpenAI has no standard video part. The value is {url: "data:video/mp4;base64,..."} or a bare string.
                string url = "";
                if (part.TryGetProperty("video_url", out var vu))
                    url = vu.ValueKind == JsonValueKind.String
                        ? vu.GetString() ?? ""
                        : vu.ValueKind == JsonValueKind.Object && vu.TryGetProperty("url", out var vurl) ? vurl.GetString() ?? "" : "";
                if (string.IsNullOrEmpty(url))
                    throw new ImageContentException($"{type} content part is missing a base64 'video_url'.");
                VideoContent.CheckCap(videos.Count);
                videos.Add(VideoContent.FromDataUrl(url, lfm3Video, museVideo));
                sb.Append(museMarkers?.Video ?? VideoContent.Placeholder);
            }
            else if (type is "image_url" or "input_image")
            {
                // image_url is either {url:"data:..."} (chat completions) or a bare string url.
                string url = "";
                if (part.TryGetProperty("image_url", out var iu))
                    url = iu.ValueKind == JsonValueKind.String
                        ? iu.GetString() ?? ""
                        : iu.ValueKind == JsonValueKind.Object && iu.TryGetProperty("url", out var u) ? u.GetString() ?? "" : "";
                if (string.IsNullOrEmpty(url))
                    throw new ImageContentException($"{type} content part is missing a base64 'image_url'.");
                ImageContent.CheckCap(images.Count);
                images.Add(ImageContent.FromDataUrl(url));
                sb.Append(museMarkers?.Image ?? ImageContent.Placeholder);
            }
        }
        return sb.ToString();
    }

    /// <summary>True when OpenAI <c>tool_choice</c> is the string <c>"none"</c> (no tool use forced
    /// off) — the one value for which argument-grammar constraint must not engage.</summary>
    private static bool IsToolChoiceNone(JsonElement? toolChoice) =>
        toolChoice is { ValueKind: JsonValueKind.String } tc
        && string.Equals(tc.GetString(), "none", StringComparison.Ordinal);

    /// <summary>True when OpenAI <c>tool_choice</c> is the string <c>"required"</c>, which this
    /// server cannot honour — see the rejection at the call site for why it 400s instead of being
    /// ignored.</summary>
    /// <summary>Writes the standard OpenAI-shaped 400 body used by this handler.</summary>
    internal static async Task WriteBadRequestAsync(HttpContext ctx, string message)
    {
        ctx.Response.StatusCode = 400;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", message),
                OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
    }

    /// <summary>A28: a prompt past the context window, as a 400 with OpenAI's <c>context_length_exceeded</c> code.</summary>
    private static async Task WriteContextLimitAsync(HttpContext ctx, ContextLimitExceededException ex)
    {
        ctx.Response.StatusCode = ContextLimitRefusal.StatusCode;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(
                new ErrorResponse(ContextLimitRefusal.ErrorType, ContextLimitRefusal.Message(ex), ContextLimitRefusal.ErrorCode),
                OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
    }

    private static bool IsToolChoiceRequired(JsonElement? toolChoice) =>
        toolChoice is { ValueKind: JsonValueKind.String } tc
        && string.Equals(tc.GetString(), "required", StringComparison.Ordinal);

    /// <summary>
    /// The function name from an object-form <c>tool_choice</c>
    /// (<c>{"type":"function","function":{"name":"X"}}</c>), or null for any other shape. Tolerates
    /// a missing <c>type</c> so long as a function name is present, since clients vary.
    /// </summary>
    private static string? GetToolChoiceFunctionName(JsonElement? toolChoice)
    {
        if (toolChoice is not { ValueKind: JsonValueKind.Object } tc) return null;
        if (!tc.TryGetProperty("function", out var fn) || fn.ValueKind != JsonValueKind.Object) return null;
        if (!fn.TryGetProperty("name", out var name) || name.ValueKind != JsonValueKind.String) return null;
        var value = name.GetString();
        return string.IsNullOrEmpty(value) ? null : value;
    }

    /// <summary>A JSON-string tool-call argument as an object when it parses to one; otherwise the value unchanged.</summary>
    private static object? ArgumentsObject(object? arguments)
    {
        if (arguments is not string s || string.IsNullOrWhiteSpace(s)) return arguments;
        try
        {
            using var doc = JsonDocument.Parse(s);
            return doc.RootElement.ValueKind == JsonValueKind.Object ? JinjaChatTemplate.JsonElementToObject(doc.RootElement) : arguments;
        }
        catch (JsonException)
        {
            return arguments;
        }
    }

    /// <summary>
    /// The thinking flag and the template variables of one request, resolved the way chat completions resolves them. The
    /// saved-cache endpoints call it too, so a cached document renders exactly as the same messages do in a chat.
    /// </summary>
    internal static bool ResolveThinking(
        ChatCompletionRequest req, ChatTemplateRenderer chatTemplate, OpenTailStingrayServerOptions options,
        out Dictionary<string, object?>? templateVars, bool schemaOutput = false)
    {
        // When enable_thinking is absent the default depends on the model family (see ChatTemplateRenderer.ModelDefaultsThinkingOff);
        // an explicit flag always wins. Server-level DisableThinking forces reasoning off regardless.
        bool enableThinking = (req.EnableThinking ?? !chatTemplate.ModelDefaultsThinkingOff) && !options.DisableThinking;
        templateVars = TemplateVars(req, options.DisableThinking, ref enableThinking);
        if (templateVars != null && templateVars.TryGetValue("reasoning_effort", out var effortVar) && effortVar is string effortText)
            templateVars["reasoning_effort"] = chatTemplate.NormalizeReasoningEffort(effortText);
        if (schemaOutput)
        {
            // Schema output never opens a thinking block (features plan 7.1): the flag and the effort both say off.
            enableThinking = false;
            if (templateVars != null && templateVars.ContainsKey("reasoning_effort")) templateVars["reasoning_effort"] = "off";
        }
        return enableThinking;
    }

    /// <summary>True when the request asks for thinking: enable_thinking true, the same in chat_template_kwargs, or a reasoning effort other than off.</summary>
    private static bool ThinkingAskedFor(ChatCompletionRequest req)
    {
        if (req.EnableThinking == true) return true;
        if (req.ChatTemplateKwargs is { } kwargs && kwargs.TryGetValue("enable_thinking", out JsonElement kw) && kw.ValueKind == JsonValueKind.True)
            return true;
        return req.ReasoningEffort is { } effort && effort.ToString() is not ("off" or "none" or "");
    }

    /// <summary>
    /// Extra template variables from the request: chat_template_kwargs entries and the top-level reasoning_effort. An
    /// explicit enable_thinking in the kwargs replaces the computed flag; a reasoning_effort without one sets the flag
    /// from the effort ("off" or "none" is off), so a template that checks both (Qwen4) never sees them conflict.
    /// Server-level DisableThinking still forces thinking off.
    /// </summary>
    private static Dictionary<string, object?>? TemplateVars(ChatCompletionRequest req, bool disableThinking, ref bool enableThinking)
    {
        if (req.ChatTemplateKwargs is not { Count: > 0 } && req.ReasoningEffort is null) return null;
        var vars = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (req.ChatTemplateKwargs != null)
            foreach (var (k, v) in req.ChatTemplateKwargs)
                vars[k] = JinjaChatTemplate.JsonElementToObject(v);
        if (req.ReasoningEffort is { } effort && !vars.ContainsKey("reasoning_effort"))
            vars["reasoning_effort"] = effort;
        if (vars.TryGetValue("enable_thinking", out var et) && et is bool explicitThinking)
            enableThinking = explicitThinking;
        else if (req.EnableThinking is null && vars.TryGetValue("reasoning_effort", out var ef) && ef is string e)
            enableThinking = e is not ("off" or "none");
        if (disableThinking)
        {
            enableThinking = false;
            vars.Remove("enable_thinking");
            if (vars.ContainsKey("reasoning_effort")) vars["reasoning_effort"] = "off";
        }
        vars.Remove("enable_thinking"); // carried by the enableThinking argument
        return vars;
    }

    private static bool HasToolMessages(OaiMessage[]? messages)
    {
        if (messages is null) return false;
        foreach (var m in messages)
            if (m.Role == "tool" || m.ToolCalls is { Length: > 0 })
                return true;
        return false;
    }

    /// <summary>
    /// Builds rich message dictionaries and converts OpenAI tool definitions to the
    /// <c>{type:"function", function:{...}}</c> shape the Jinja chat template expects.
    /// Mirrors <see cref="AnthropicEndpoints"/>' BuildRichMessageList but for the
    /// OpenAI wire shape: tool definitions live at top level, assistant tool calls
    /// arrive as a <c>tool_calls</c> array, and tool results arrive as a separate
    /// <c>role:"tool"</c> message with <c>tool_call_id</c>.
    /// </summary>
    internal static (List<Dictionary<string, object?>> messages, List<object?>? tools)
        BuildRichMessageList(ChatCompletionRequest req, IToolCallAdapter adapter, List<byte[]> images, List<OpenTail.Stingray.Engine.QwenVideoInput> videos, bool preserveThinking,
            bool nativeReasoning = false, bool objectArguments = false, List<float[]>? audio = null, bool lfm3Video = false, bool museVideo = false, MusePromptMarkers? museMarkers = null)
    {
        var messages = new List<Dictionary<string, object?>>();

        foreach (var m in req.Messages!)
        {
            var role = m.Role ?? "user";
            var content = FlattenContent(m.Content, images, videos, audio, lfm3Video, museVideo, museMarkers);

            if (role == "tool")
            {
                var result = adapter.RenderToolResult(m.ToolCallId ?? "", content);
                // Templates may match results to calls by id (Qwen4 puts results back in call order); llama.cpp passes it.
                if (m.ToolCallId is { Length: > 0 } && !result.ContainsKey("tool_call_id"))
                    result["tool_call_id"] = m.ToolCallId;
                messages.Add(result);
                continue;
            }

            if (role == "assistant")
            {
                // A template that renders reasoning_content itself gets it as that field (and decides with its own
                // preserve_thinking whether to keep it); others get it pasted in as a <think> block, or scrubbed.
                string textStr = nativeReasoning || !preserveThinking
                    ? ChatTemplate.ScrubAssistantThinking(content)
                    : ChatTemplate.InjectThinking(content, m.ReasoningContent);
                var msg = new Dictionary<string, object?>(StringComparer.Ordinal)
                {
                    ["role"]    = "assistant",
                    ["content"] = textStr,
                };
                if (nativeReasoning && m.ReasoningContent is { Length: > 0 })
                    msg["reasoning_content"] = m.ReasoningContent;
                if (m.ToolCalls is { Length: > 0 })
                {
                    var toolCalls = new List<object?>();
                    foreach (var tc in m.ToolCalls)
                    {
                        // Source-gen JSON sets non-nullable record properties to null when the
                        // payload omits them — guard so malformed history doesn't NRE the request.
                        toolCalls.Add(new Dictionary<string, object?>(StringComparer.Ordinal)
                        {
                            ["id"]   = tc.Id,
                            ["type"] = tc.Type,
                            ["function"] = new Dictionary<string, object?>(StringComparer.Ordinal)
                            {
                                ["name"]      = tc.Function?.Name,
                                // OpenAI stringifies arguments; pass through as-is, unless the template needs an
                                // object (RequiresObjectArguments), as llama.cpp converts them.
                                ["arguments"] = objectArguments ? ArgumentsObject(tc.Function?.Arguments) : tc.Function?.Arguments,
                            },
                        });
                    }
                    msg["tool_calls"] = (object?)toolCalls;
                }
                messages.Add(msg);
                continue;
            }

            // system / user / other roles
            messages.Add(new(StringComparer.Ordinal) { ["role"] = role, ["content"] = content });
        }

        List<object?>? toolsList = null;
        if (req.Tools is { Length: > 0 })
        {
            toolsList = req.Tools
                .Select(t => (object?)new Dictionary<string, object?>(StringComparer.Ordinal)
                {
                    ["type"] = t.Type,
                    ["function"] = new Dictionary<string, object?>(StringComparer.Ordinal)
                    {
                        ["name"]        = t.Function?.Name,
                        ["description"] = t.Function?.Description,
                        ["parameters"]  = t.Function?.Parameters,
                    },
                })
                .ToList();
        }

        return (messages, toolsList);
    }

    internal static async Task WriteEvent(HttpResponse response, string data)
    {
        await response.WriteAsync($"data: {data}\n\n", response.HttpContext.RequestAborted);
        await response.Body.FlushAsync(response.HttpContext.RequestAborted);
    }

    /// <summary>Shared priority order for the streaming and non-streaming handlers: a tool call
    /// in progress always wins, then any form of budget truncation, else a natural stop.</summary>
    private static string DetermineFinishReason(bool hasToolCalls, bool truncatedCall, bool truncatedByMaxTokens) =>
        hasToolCalls ? "tool_calls"
        : truncatedCall || truncatedByMaxTokens ? "length"
        : "stop";
}

// ── Request / Response types ──────────────────────────────────────────────────

public sealed record ChatCompletionRequest(
    string? Model,
    OaiMessage[]? Messages,
    int? MaxTokens,
    float? Temperature,
    float? TopP,
    bool? Stream,
    Dictionary<string, float>? LogitBias,
    ResponseFormat? ResponseFormat,
    [property: JsonPropertyName("enable_thinking")] bool? EnableThinking = null,
    [property: JsonPropertyName("max_thinking_tokens")] int? MaxThinkingTokens = null,
    OaiTool[]? Tools = null,
    [property: JsonPropertyName("tool_choice")] JsonElement? ToolChoice = null,
    // When true, prior assistant turns' reasoning_content is re-inlined as a leading <think>
    // block instead of being stripped (OpenTailStingrayServerOptions.PreserveThinking is the
    // server-wide default when this is absent). Off by default, matching the pre-existing
    // ChatTemplate.ScrubAssistantThinking behavior.
    [property: JsonPropertyName("preserve_thinking")] bool? PreserveThinking = null,
    // Extra chat-template variables, as llama-server's chat_template_kwargs (e.g. {"reasoning_effort": "low"} for
    // Qwen4, whose template knows xhigh, high, low and off). Each entry becomes a top-level template variable.
    [property: JsonPropertyName("chat_template_kwargs")] Dictionary<string, JsonElement>? ChatTemplateKwargs = null,
    // OpenAI's top-level reasoning_effort, passed to the template as the variable of that name. The template decides
    // which values it accepts (Qwen4: xhigh, high, low, off; others ignore it); a value it rejects is a 400.
    [property: JsonPropertyName("reasoning_effort")] string? ReasoningEffort = null,
    // Opt-in per-response timing detail (§8 Phase 2 item 3 of the QoL plan). See
    // ResponseTimingExtension.cs for why this is opt-in rather than always-on. Non-streaming only
    // for now; a streaming request setting this flag gets no extension chunk.
    [property: JsonPropertyName("opentail_timing")] bool? OpentailTiming = null,
    [property: JsonPropertyName("presence_penalty")] float? PresencePenalty = null,
    [property: JsonPropertyName("frequency_penalty")] float? FrequencyPenalty = null,
    // Skills (e.g. fetched client-side from a registry such as skills.sh) folded into this
    // request before rendering: each skill's Instructions become a prepended system-message
    // segment, and its Tools merge into the effective declared tools alongside `tools` — see
    // ApplySkills. docs/051.
    [property: JsonPropertyName("skills")] WireSkill[]? Skills = null,
    // The newer name for max_tokens; wins when both are sent (OpenAI deprecates max_tokens).
    [property: JsonPropertyName("max_completion_tokens")] int? MaxCompletionTokens = null,
    // Seeds the sampler RNG (SamplingParams.Seed): the same seed and prompt give the same text at temperature > 0.
    [property: JsonPropertyName("seed")] int? Seed = null,
    // Not an OpenAI field, but common in clients that also talk to llama.cpp; SamplingParams.TopK.
    [property: JsonPropertyName("top_k")] int? TopK = null,
    // Number of choices. Only 1 is supported; any other value is a 400 (RequestParameterValidation).
    [property: JsonPropertyName("n")] int? N = null,
    // One stop string or an array of up to 4 (RequestParameterValidation.ParseOpenAiStops). Generation is cut before the first match
    // and cancelled; finish_reason stays "stop".
    [property: JsonPropertyName("stop")] JsonElement? Stop = null,
    // {"include_usage": true} adds a final usage chunk (empty choices) to a streaming response, as OpenAI SDKs expect.
    [property: JsonPropertyName("stream_options")] StreamOptions? StreamOptions = null,
    // Server-side tools (MCP, ServerToolLoop) offered to this request: server names, or "*" for every configured
    // server. An empty array turns the server default off for this request; an unknown name is a 400.
    [property: JsonPropertyName("stingray_tools")] string[]? StingrayTools = null,
    // The collection the answer is drawn from (features plan 5.3), and how many chunks go into the prompt (default 5).
    [property: JsonPropertyName("stingray_collection")] string? StingrayCollection = null,
    [property: JsonPropertyName("stingray_collection_top_n")] int? StingrayCollectionTopN = null,
    [property: JsonPropertyName("stingray_collection_copy_drafts")] bool? StingrayCollectionCopyDrafts = null);

public sealed record StreamOptions([property: JsonPropertyName("include_usage")] bool? IncludeUsage = null);

/// <summary>
/// Message in an OpenAI <c>/v1/chat/completions</c> request. Both single-string
/// <c>content</c> and structured fields are supported; an assistant message echoing
/// a prior tool call uses <see cref="ToolCalls"/> in place of (or alongside) text,
/// and a <c>role: "tool"</c> message carries <see cref="ToolCallId"/> + the result
/// text in <see cref="Content"/>.
/// </summary>
public sealed record OaiMessage(
    string? Role,
    // string for plain text, or an array of content parts ({type:"text"} / {type:"image_url"})
    // for multimodal requests (issue #253). JsonElement accepts both shapes via source-gen.
    JsonElement? Content,
    [property: JsonPropertyName("tool_call_id")] string? ToolCallId = null,
    [property: JsonPropertyName("tool_calls")] OaiToolCall[]? ToolCalls = null,
    string? Name = null,
    // Reasoning from a prior assistant turn, as echoed back by a client that captured it from
    // this same field on the response (see OaiAssistantMessage.ReasoningContent). Only consulted
    // when the request sets preserve_thinking; ChatTemplate.InjectThinking re-inlines it as a
    // leading <think> block ahead of Content.
    [property: JsonPropertyName("reasoning_content")] string? ReasoningContent = null);

/// <summary>
/// OpenAI tool definition. <c>function.parameters</c> is the JSON Schema; we keep it
/// as a raw <see cref="JsonElement"/> so it round-trips through the Jinja template unchanged.
/// <see cref="Function"/> is nullable because source-gen deserialization sets a missing
/// JSON object to <c>null</c> even on a non-nullable property; the endpoint guards on it.
/// </summary>
public sealed record OaiTool(string Type, OaiToolFunction? Function);

public sealed record OaiToolFunction(
    string Name,
    string? Description,
    JsonElement? Parameters);

/// <summary>
/// Single tool-call entry. Emitted on assistant messages (in responses) and accepted
/// on history-side assistant messages (in requests). OpenAI's spec uses a stringly
/// JSON-encoded <c>arguments</c> field.
/// </summary>
public sealed record OaiToolCall(
    string Id,
    string Type,
    OaiToolCallFunction? Function);

// Name is null only on a streamed arguments fragment after the call's first delta.
public sealed record OaiToolCallFunction(string? Name, string Arguments);

public sealed record ChatCompletionResponse(
    string Id,
    string Object,
    long Created,
    string Model,
    CompletionChoice[] Choices,
    ChatUsage Usage,
    [property: JsonPropertyName("opentail_timing")] OpenTailResponseTiming? OpenTailTiming = null,
    // Server-side tool calls the server ran to produce this answer (ServerToolLoop). Omitted unless a tool ran.
    [property: JsonPropertyName("stingray_tool_trace")] ServerToolTraceEntry[]? StingrayToolTrace = null,
    // The collection chunks the answer was built from (features plan 5.3). Omitted unless a collection was asked for.
    [property: JsonPropertyName("stingray_sources")] CollectionSourceResponse[]? StingraySources = null,
    // Pictures the built-in image tool made for this answer (features plan 1.1-1.3). Omitted unless a picture was made; the
    // model never sees them. Non-streaming answers only for now.
    [property: JsonPropertyName("stingray_images")] ChatImageResponse[]? StingrayImages = null,
    [property: JsonPropertyName("stingray_audio")] ChatAudioResponse[]? StingrayAudio = null,
    [property: JsonPropertyName("stingray_video")] ChatVideoResponse[]? StingrayVideo = null);

public sealed record CompletionChoice(int Index, OaiAssistantMessage Message, string? FinishReason);
public sealed record OaiAssistantMessage(
    string Role,
    string? Content,
    [property: JsonPropertyName("reasoning_content")] string? ReasoningContent = null,
    [property: JsonPropertyName("tool_calls")] OaiToolCall[]? ToolCalls = null);
public sealed record ChatUsage(
    int PromptTokens,
    int CompletionTokens,
    int TotalTokens,
    [property: JsonPropertyName("completion_tokens_details")] CompletionTokensDetails? CompletionTokensDetails = null,
    [property: JsonPropertyName("prompt_tokens_details")] PromptTokensDetails? PromptTokensDetails = null);
/// <summary>OpenAI's <c>usage.prompt_tokens_details</c>: <c>cached_tokens</c> is how many prompt
/// tokens came from the engine's prefix reuse instead of being processed again. Omitted when the
/// engine supplied no per-request stats.</summary>
public sealed record PromptTokensDetails(
    [property: JsonPropertyName("cached_tokens")] int CachedTokens)
{
    public static PromptTokensDetails? From(OpenTail.Stingray.Engine.GenerationStats? stats) =>
        stats is null ? null : new PromptTokensDetails(stats.ReusedTokens);
}
public sealed record CompletionTokensDetails(
    [property: JsonPropertyName("reasoning_tokens")] int ReasoningTokens);

public sealed record ChatCompletionChunk(
    string Id,
    string Object,
    long Created,
    string Model,
    ChunkChoice[] Choices,
    ChatUsage? Usage = null);

public sealed record ChunkChoice(int Index, ChunkDelta Delta, string? FinishReason);
public sealed record ChunkDelta(
    string? Role,
    string? Content,
    [property: JsonPropertyName("reasoning_content")] string? ReasoningContent = null,
    [property: JsonPropertyName("tool_calls")] OaiToolCallDelta[]? ToolCalls = null);

/// <summary>
/// Per-chunk tool-call delta. OpenAI streams partial tool calls in array index order
/// — clients reconstruct each call by concatenating the <c>function.arguments</c> JSON
/// fragments across deltas sharing the same <see cref="Index"/>. We emit the full call
/// in a single delta (matching how the engine surfaces a complete <c>tool_use</c> block).
/// </summary>
public sealed record OaiToolCallDelta(
    int Index,
    string? Id,
    string? Type,
    OaiToolCallFunction? Function);

public sealed record ModelsResponse(string Object, ModelInfo[] Data);
public sealed record ModelInfo(string Id, string Object, long Created, string OwnedBy);

/// <summary>
/// OpenAI <c>response_format</c> (issue #423 follow-up). <c>type:"json_schema"</c> follows OpenAI's
/// own nested wire shape (<see cref="JsonSchema"/>.Schema); <c>type:"json_object"</c> additionally
/// accepts a flat <see cref="Schema"/> (llama.cpp's <c>response_format.schema</c> extension) for a
/// schema without the OpenAI envelope's <c>name</c>/<c>strict</c>. Either shape, when a schema is
/// present, constrains the whole response via <see cref="OpenTail.Stingray.Core.Grammar.JsonSchemaOutputConstraint"/>.
/// </summary>
public sealed record ResponseFormat(string? Type, JsonSchemaSpec? JsonSchema = null, JsonElement? Schema = null, bool? Ordered = null);

/// <summary>OpenAI's <c>response_format.json_schema</c> envelope. Only <see cref="Schema"/> and
/// <see cref="Ordered"/> (OpenTail.Stingray extension, issue #425: require properties in declaration
/// order) are consumed; <see cref="Name"/>/<see cref="Strict"/> round-trip but aren't validated
/// (matching llama.cpp's own server behavior).</summary>
public sealed record JsonSchemaSpec(string? Name, JsonElement? Schema, bool? Strict = null, bool? Ordered = null);

public sealed record ErrorResponse(string Type, string Message, string? Code = null)
{
    // The flat Type/Message fields stay (existing consumers read them); this adds the {"error": {...}} object OpenAI clients parse.
    // Code is OpenAI's machine-readable error code (e.g. "context_length_exceeded"); null is omitted from the JSON.
    public ErrorDetail Error => new(Message, Type, Code);
}

public sealed record ErrorDetail(string Message, string Type, string? Code = null);
