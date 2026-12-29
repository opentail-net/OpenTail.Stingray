using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>One chunk a chat answer was built from. Returned as <c>stingray_sources</c> on a non-streamed answer.</summary>
public sealed record CollectionSourceResponse(string Collection, string Document, int ChunkIndex, float Score);

/// <summary>
/// The chat use of collections (features plan 5.3). A chat request that names <c>stingray_collection</c> is answered from that
/// collection: the nearest chunks to the last user message go into the prompt as a system message just before it, each
/// labelled with its document, and the answer returns them as <c>stingray_sources</c>. Opt-in per request; a request without
/// the field is untouched.
/// </summary>
public static class CollectionChat
{
    internal const string SourcesItemKey = "stingray.collection_sources";
    internal const string CopyDocumentsItemKey = "stingray.collection_copy_documents";

    /// <summary>
    /// Retrieves the excerpts for the last user message and returns the request with them inserted. Returns null after writing
    /// an error response. The sources are kept on <paramref name="ctx"/> for the answer writer.
    /// </summary>
    public static async Task<ChatCompletionRequest?> AddExcerptsAsync(
        HttpContext ctx, ChatCompletionRequest req, CollectionStore store, ICollectionEncoders encoders)
    {
        string name = req.StingrayCollection!;
        if (!CollectionStore.IsValidName(name))
        {
            await WriteErrorAsync(ctx, 400, CollectionEndpoints.InvalidRequest, "stingray_collection: " + CollectionEndpoints.NameMessage);
            return null;
        }
        int topN = req.StingrayCollectionTopN ?? CollectionEndpoints.DefaultTopN;
        if (topN is < 1 or > CollectionEndpoints.MaxTopN)
        {
            await WriteErrorAsync(ctx, 400, CollectionEndpoints.InvalidRequest,
                $"stingray_collection_top_n must be from 1 to {CollectionEndpoints.MaxTopN}.");
            return null;
        }
        string? query = LastUserText(req.Messages ?? []);
        if (string.IsNullOrWhiteSpace(query))
        {
            await WriteErrorAsync(ctx, 400, CollectionEndpoints.InvalidRequest,
                "stingray_collection needs a user message with text to search the collection for.");
            return null;
        }

        try
        {
            if (store.DirectoryPath is null)
            {
                await WriteErrorAsync(ctx, 501, CollectionEndpoints.NotImplemented, CollectionEndpoints.NoDirectoryMessage);
                return null;
            }
            CollectionAnswer? answer = await CollectionRetrieval.QueryAsync(
                store, encoders, name, query, CollectionEndpoints.DefaultTopK, topN, ctx.RequestAborted,
                CollectionEndpoints.DefaultLexicalPool, req.StingrayCollectionCopyDrafts == true);
            if (answer is null)
            {
                await WriteErrorAsync(ctx, 404, CollectionEndpoints.NotFound, $"There is no collection named '{name}'.");
                return null;
            }

            if (answer.CopyDocuments is { Count: > 0 } documents) ctx.Items[CopyDocumentsItemKey] = documents;
            ctx.Items[SourcesItemKey] = answer.Hits
                .Select(h => new CollectionSourceResponse(answer.Collection, h.Document, h.ChunkIndex, h.Score))
                .ToArray();
            if (answer.Hits.Count == 0) return req;

            var messages = (req.Messages ?? []).ToList();
            int insertAt = messages.FindLastIndex(m => m?.Role == "user");
            messages.Insert(insertAt, new OaiMessage("system", JsonSerializer.SerializeToElement(ExcerptPrompt(answer))));
            return req with { Messages = messages.ToArray() };
        }
        catch (CollectionConflictException ex) { await WriteErrorAsync(ctx, 409, CollectionEndpoints.Conflict, ex.Message); }
        catch (CollectionEncoderException ex) { await WriteErrorAsync(ctx, 501, CollectionEndpoints.NotImplemented, ex.Message); }
        catch (CollectionFormatException ex) { await WriteErrorAsync(ctx, 500, CollectionEndpoints.ServerError, ex.Message); }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested) { }
        return null;
    }

    /// <summary>The sources of this request's answer, or null when no collection was asked for.</summary>
    public static CollectionSourceResponse[]? SourcesFrom(HttpContext ctx) =>
        ctx.Items.TryGetValue(SourcesItemKey, out object? value) ? value as CollectionSourceResponse[] : null;

    /// <summary>The text of the last user message: a plain string, or the text parts of a multimodal message.</summary>
    internal static string? LastUserText(OaiMessage[] messages)
    {
        for (int i = messages.Length - 1; i >= 0; i--)
        {
            OaiMessage? m = messages[i];
            if (m is null || m.Role != "user" || m.Content is not { } content) continue;
            if (content.ValueKind == JsonValueKind.String) return content.GetString();
            if (content.ValueKind == JsonValueKind.Array)
            {
                var parts = new List<string>();
                foreach (JsonElement part in content.EnumerateArray())
                {
                    if (part.ValueKind == JsonValueKind.Object
                        && part.TryGetProperty("type", out JsonElement type) && type.GetString() == "text"
                        && part.TryGetProperty("text", out JsonElement text) && text.GetString() is { } s)
                        parts.Add(s);
                }
                return string.Join("\n", parts);
            }
            return null;
        }
        return null;
    }

    private static string ExcerptPrompt(CollectionAnswer answer)
    {
        var sb = new StringBuilder();
        sb.Append("Answer the question from these excerpts of the collection '").Append(answer.Collection)
          .Append("'. When you use one, name its document in square brackets. If the excerpts do not answer the question, say so.");
        for (int i = 0; i < answer.Hits.Count; i++)
        {
            CollectionHit h = answer.Hits[i];
            sb.Append("\n\n[").Append(i + 1).Append("] ").Append(h.Document).Append(" (chunk ").Append(h.ChunkIndex).Append("):\n").Append(h.Text);
        }
        return sb.ToString();
    }

    private static async Task WriteErrorAsync(HttpContext ctx, int status, string type, string message)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse(type, message), OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
    }
}
