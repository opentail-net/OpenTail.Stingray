using System.Diagnostics;
using System.Text.Json.Serialization.Metadata;
using OpenTail.Stingray.Server.SavedCaches;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>One message of a saved document (<c>POST /v1/caches</c>).</summary>
public sealed record CacheMessage(string? Role, string? Content);

/// <summary>
/// Body of <c>POST /v1/caches</c>: the document as chat messages, the name to save it under, and the two thinking options
/// chat takes. The document must be a prefix of every chat that should reuse it, rendered the same way.
/// </summary>
public sealed record CacheCreateRequest(string? Name, CacheMessage[]? Messages, bool? EnableThinking = null, string? ReasoningEffort = null);

/// <summary>Response of <c>POST /v1/caches</c>. <c>Loaded</c> is true when the state is pinned in the engine.</summary>
public sealed record CacheCreateResponse(
    string Name, int Tokens, long Bytes, double PrefillSeconds, double SaveSeconds, bool Loaded, string? Reason = null);

/// <summary>One saved cache in <c>GET /v1/caches</c>. Tokens and created time are absent when the header cannot be read.</summary>
public sealed record CacheEntryResponse(
    string Name, int? Tokens, long Bytes, DateTime? CreatedUtc, bool Loaded, bool Compatible, string? Reason = null);

/// <summary>Response of <c>GET /v1/caches</c>.</summary>
public sealed record CacheListResponse(CacheEntryResponse[] Data);

/// <summary>Response of <c>POST /v1/caches/{name}/load</c>.</summary>
public sealed record CacheLoadResponse(string Name, int Tokens, double LoadSeconds);

/// <summary>Response of <c>DELETE /v1/caches/{name}</c>.</summary>
public sealed record CacheDeleteResponse(string Name, bool Deleted);

/// <summary>
/// Saved document caches (features plan 2026-12-12, item 2):
/// <list type="bullet">
/// <item><c>POST /v1/caches</c> reads a document once and saves the model state after it under a name.</item>
/// <item><c>GET /v1/caches</c> lists the saved caches and whether each one loads into this process.</item>
/// <item><c>POST /v1/caches/{name}/load</c> pins a saved state in the engine. It also runs at startup (CacheAutoLoad).</item>
/// <item><c>DELETE /v1/caches/{name}</c> unpins and deletes a saved cache.</item>
/// </list>
/// A chat whose prompt starts with the document then resumes from the saved state instead of re-reading the document.
/// </summary>
public static class CacheEndpoints
{
    /// <summary>The 501 message when the engine cannot keep exact states. Also the text a client sees, so it names the switch.</summary>
    internal const string UnsupportedMessage =
        "Saved caches need batching mode with a prefix cache and a model that keeps exact states (Qwen4): set STINGRAY_MAX_BATCH to 2 or more.";

    internal const string MultiModelMessage =
        "Saved caches are single-model only: this server loads several models, so no one engine holds their states.";

    internal const string NoDirectoryMessage =
        "Saved caches need a folder: set STINGRAY_CACHE_DIR, or STINGRAY_MODEL so the default _caches folder can sit beside the model.";

    internal const string NameMessage =
        "name must be 1 to 64 characters: a letter or digit, then letters, digits, '.', '_' or '-'.";

    internal const string TemplateRewritesMessage =
        "This chat template rewrites earlier turns when a new one is added, so a cached document could never be reused.";

    internal const string StateNotKeptMessage = "The document's state was not kept: raise STINGRAY_PREFIX_CACHE_MB.";

    private const string InvalidRequest = "invalid_request_error";
    private const string NotFound = "not_found_error";
    private const string Conflict = "conflict_error";
    private const string NotImplemented = "not_implemented";
    private const string InsufficientStorage = "insufficient_storage";
    private const string ServerError = "server_error";

    public static IEndpointRouteBuilder MapCacheEndpoints(this IEndpointRouteBuilder app)
    {
        app.MapPost("/v1/caches", HandleCreate).WithConcurrencyLimit();
        app.MapGet("/v1/caches", HandleList);
        app.MapPost("/v1/caches/{name}/load", HandleLoad).WithConcurrencyLimit();
        app.MapDelete("/v1/caches/{name}", HandleDelete);
        return app;
    }

    private static async Task HandleCreate(
        HttpContext ctx,
        SavedCacheStore store,
        IInferenceService inference,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        CacheCreateRequest? req;
        try
        {
            req = await ctx.Request.ReadFromJsonAsync(OpenTailStingrayJsonContext.Default.CacheCreateRequest, ctx.RequestAborted);
        }
        catch (Exception ex) when (ex is JsonException or BadHttpRequestException)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, ex.Message);
            return;
        }
        if (req is null || !SavedCacheStore.IsValidName(req.Name))
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, NameMessage);
            return;
        }
        if (req.Messages is not { Length: > 0 } messages || messages.Any(m => m is null))
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, "messages must be a non-empty array of {role, content} objects.");
            return;
        }
        if (await RequireSupportAsync(ctx, store, inference) is not { } support) return;

        string name = req.Name!;
        var opts = options.Value;
        var turns = new OaiMessage[messages.Length];
        for (int i = 0; i < messages.Length; i++)
            turns[i] = new OaiMessage(messages[i].Role ?? "user", JsonSerializer.SerializeToElement(messages[i].Content ?? ""));

        // The same thinking flag, template variables and history rendering as a chat turn, so the saved prefix matches it.
        var chat = new ChatCompletionRequest(Model: null, Messages: turns, MaxTokens: null, Temperature: null, TopP: null,
            Stream: null, LogitBias: null, ResponseFormat: null, EnableThinking: req.EnableThinking,
            ReasoningEffort: req.ReasoningEffort);
        bool enableThinking = OpenAiEndpoints.ResolveThinking(chat, support.Renderer, opts, out var templateVars);
        bool preserveThinking = opts.PreserveThinking && !opts.DisableThinking;
        var history = OpenAiEndpoints.BuildMessageList(turns, null, new List<byte[]>(),
            new List<OpenTail.Stingray.Engine.QwenVideoInput>(), preserveThinking);

        string document, prompt;
        try
        {
            // The document is the history as it stands; the prompt is the same history plus the generation prefix. Both must
            // agree, and a new turn must not rewrite the history, or the saved state would never match a later chat.
            document = support.Renderer.Format(history, enableThinking, addGenerationPrompt: false, templateVars: templateVars);
            prompt = support.Renderer.Format(history, enableThinking, templateVars: templateVars);
            var probe = new List<(string role, string content)>(history) { ("user", "?") };
            string probed = support.Renderer.Format(probe, enableThinking, templateVars: templateVars);
            if (!prompt.StartsWith(document, StringComparison.Ordinal) || !probed.StartsWith(document, StringComparison.Ordinal))
            {
                await WriteErrorAsync(ctx, 400, InvalidRequest, TemplateRewritesMessage);
                return;
            }
        }
        catch (ChatTemplateException ex)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, ex.Message);
            return;
        }

        // Read the document: one token of generation, which leaves the retained state for exactly the document's tokens.
        var prefill = Stopwatch.StartNew();
        try
        {
            await foreach (var _ in support.Engine.GenerateChunksAsync(prompt,
                               new SamplingParams { Temperature = 0f, MaxNewTokens = 1 }, ctx.RequestAborted, document))
            {
            }
        }
        catch (ContextLimitExceededException ex)
        {
            await WriteErrorAsync(ctx, 400, InvalidRequest, ex.Message);
            return;
        }
        double prefillSeconds = prefill.Elapsed.TotalSeconds;

        SavedPrefixState? state = await support.Host.ExportPrefixStateAsync(document, ctx.RequestAborted);
        if (state is null)
        {
            await WriteErrorAsync(ctx, 500, ServerError, StateNotKeptMessage);
            return;
        }

        // A cache of this name that is pinned with other tokens is replaced: its pin is released once the new file is written.
        int[]? replaced = await PinnedTokensAsync(store, name, ctx.RequestAborted);
        var save = Stopwatch.StartNew();
        long bytes;
        try
        {
            bytes = await store.SaveAsync(name, IdentityFor(ctx, store, support.Renderer), state.Tokens, state.State, ctx.RequestAborted);
        }
        catch (SavedCacheBudgetException ex)
        {
            await WriteErrorAsync(ctx, 507, InsufficientStorage, ex.Message);
            return;
        }
        double saveSeconds = save.Elapsed.TotalSeconds;
        if (replaced is not null && !replaced.AsSpan().SequenceEqual(state.Tokens.AsSpan()))
            await support.Host.ReleasePrefixStateAsync(replaced, ctx.RequestAborted);

        // Pin it, so every chat that starts with the document finds it. A budget refusal keeps the file and reports why.
        bool loaded = false;
        string? reason = null;
        try
        {
            await support.Host.ImportPrefixStateAsync(state, ctx.RequestAborted);
            loaded = true;
        }
        catch (InvalidOperationException ex)
        {
            reason = ex.Message;
        }
        if (loaded) store.MarkLoaded(name);
        else store.MarkUnloaded(name);

        await WriteJsonAsync(ctx, 200,
            new CacheCreateResponse(name, state.Tokens.Length, bytes, prefillSeconds, saveSeconds, loaded, reason),
            OpenTailStingrayJsonContext.Default.CacheCreateResponse);
    }

    private static async Task HandleList(HttpContext ctx, SavedCacheStore store, IInferenceService inference)
    {
        if (inference.IsMultiModel)
        {
            await WriteErrorAsync(ctx, 501, NotImplemented, MultiModelMessage);
            return;
        }
        if (store.DirectoryPath is null)
        {
            await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage);
            return;
        }
        // Resolving the engine loads the model, so the identity below reads the real chat template and tokenizer.
        _ = ctx.RequestServices.GetRequiredService<IInferenceEngine>();
        var identity = IdentityFor(ctx, store, ctx.RequestServices.GetRequiredService<ChatTemplateRenderer>());
        var entries = await store.ListAsync(identity, ctx.RequestAborted);
        var data = entries
            .Select(e => new CacheEntryResponse(e.Name, e.Header?.TokenCount, e.Bytes, e.Header?.CreatedUtc, e.Loaded, e.Compatible, e.Reason))
            .ToArray();
        await WriteJsonAsync(ctx, 200, new CacheListResponse(data), OpenTailStingrayJsonContext.Default.CacheListResponse);
    }

    private static async Task HandleLoad(HttpContext ctx, string name, SavedCacheStore store, IInferenceService inference)
    {
        if (!SavedCacheStore.IsValidName(name))
        {
            await WriteErrorAsync(ctx, 404, NotFound, $"There is no saved cache named '{name}'.");
            return;
        }
        if (await RequireSupportAsync(ctx, store, inference) is not { } support) return;
        if (!store.Exists(name))
        {
            await WriteErrorAsync(ctx, 404, NotFound, $"There is no saved cache named '{name}'.");
            return;
        }

        SavedCacheContents? contents;
        try
        {
            contents = await store.ReadAsync(name, includeState: true, ctx.RequestAborted);
        }
        catch (SavedCacheException ex)
        {
            await WriteErrorAsync(ctx, 409, Conflict, $"Saved cache '{name}' cannot be loaded: {ex.Message}.");
            return;
        }
        if (contents is null)
        {
            await WriteErrorAsync(ctx, 404, NotFound, $"There is no saved cache named '{name}'.");
            return;
        }
        if (IdentityFor(ctx, store, support.Renderer).Mismatch(contents.Header) is { } mismatch)
        {
            await WriteErrorAsync(ctx, 409, Conflict, $"Saved cache '{name}' cannot be loaded here: {mismatch}.");
            return;
        }

        var load = Stopwatch.StartNew();
        try
        {
            await support.Host.ImportPrefixStateAsync(new SavedPrefixState(contents.Tokens, contents.State!), ctx.RequestAborted);
        }
        catch (InvalidOperationException ex)
        {
            await WriteErrorAsync(ctx, 507, InsufficientStorage, ex.Message);
            return;
        }
        store.MarkLoaded(name);
        await WriteJsonAsync(ctx, 200,
            new CacheLoadResponse(name, contents.Tokens.Length, load.Elapsed.TotalSeconds),
            OpenTailStingrayJsonContext.Default.CacheLoadResponse);
    }

    private static async Task HandleDelete(HttpContext ctx, string name, SavedCacheStore store)
    {
        if (store.DirectoryPath is null)
        {
            await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage);
            return;
        }
        if (!SavedCacheStore.IsValidName(name) || !store.Exists(name))
        {
            await WriteErrorAsync(ctx, 404, NotFound, $"There is no saved cache named '{name}'.");
            return;
        }

        // A pinned state is released first. A file that cannot be read has no tokens to release; it is deleted all the same.
        int[]? pinned = await PinnedTokensAsync(store, name, ctx.RequestAborted);
        if (pinned is not null
            && ctx.RequestServices.GetRequiredService<IInferenceEngine>() is ISavedPrefixStateHost { SupportsSavedPrefixStates: true } host)
            await host.ReleasePrefixStateAsync(pinned, ctx.RequestAborted);

        if (!await store.DeleteAsync(name, ctx.RequestAborted))
        {
            await WriteErrorAsync(ctx, 404, NotFound, $"There is no saved cache named '{name}'.");
            return;
        }
        await WriteJsonAsync(ctx, 200, new CacheDeleteResponse(name, true), OpenTailStingrayJsonContext.Default.CacheDeleteResponse);
    }

    /// <summary>
    /// The engine's saved-state host and the chat renderer for a save or load. Writes the 501 and returns null when the
    /// server cannot save states: multi-model, no folder, or an engine that does not keep exact states.
    /// </summary>
    private static async Task<EngineSupport?> RequireSupportAsync(HttpContext ctx, SavedCacheStore store, IInferenceService inference)
    {
        if (inference.IsMultiModel)
        {
            await WriteErrorAsync(ctx, 501, NotImplemented, MultiModelMessage);
            return null;
        }
        if (store.DirectoryPath is null)
        {
            await WriteErrorAsync(ctx, 501, NotImplemented, NoDirectoryMessage);
            return null;
        }
        var engine = ctx.RequestServices.GetRequiredService<IInferenceEngine>();
        if (engine is not ISavedPrefixStateHost { SupportsSavedPrefixStates: true } host)
        {
            await WriteErrorAsync(ctx, 501, NotImplemented, UnsupportedMessage);
            return null;
        }
        return new EngineSupport(engine, host, ctx.RequestServices.GetRequiredService<ChatTemplateRenderer>());
    }

    private sealed record EngineSupport(IInferenceEngine Engine, ISavedPrefixStateHost Host, ChatTemplateRenderer Renderer);

    private static SavedCacheIdentity IdentityFor(HttpContext ctx, SavedCacheStore store, ChatTemplateRenderer renderer) =>
        store.GetIdentity(renderer, ctx.RequestServices.GetRequiredService<TokenizerRelay>().Tokenizer);

    /// <summary>The tokens of a cache whose state is pinned in this process, or null when it is not pinned or cannot be read.</summary>
    private static async Task<int[]?> PinnedTokensAsync(SavedCacheStore store, string name, CancellationToken ct)
    {
        if (!store.IsLoaded(name)) return null;
        try
        {
            return (await store.ReadAsync(name, includeState: false, ct))?.Tokens;
        }
        catch (SavedCacheException)
        {
            return null;
        }
    }

    private static Task WriteErrorAsync(HttpContext ctx, int status, string type, string message) =>
        WriteJsonAsync(ctx, status, new ErrorResponse(type, message), OpenTailStingrayJsonContext.Default.ErrorResponse);

    private static async Task WriteJsonAsync<T>(HttpContext ctx, int status, T value, JsonTypeInfo<T> typeInfo)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(JsonSerializer.Serialize(value, typeInfo), ctx.RequestAborted);
    }
}
