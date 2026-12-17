using System.Text.Json;
using OpenTail.Stingray.Core.Grammar;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Structured output for <c>/v1/responses</c> (features plan 7.1). <c>text.format</c> with <c>type: "json_schema"</c> compiles its
/// schema to the same token grammar the chat route uses, so the model's output is held to the schema from its first token.
/// <c>type: "text"</c> and <c>"json_object"</c> add no constraint, as on chat (valid JSON is not enforced without a schema).
/// </summary>
internal static class ResponsesStructuredOutput
{
    /// <summary>True when the request asks for schema-constrained output.</summary>
    public static bool Requested(ResponsesRequest req) => FormatType(req) == "json_schema";

    /// <summary>
    /// Builds the constraint for the request. Returns (true, null) when no schema is asked for, (true, constraint) when one is,
    /// and (false, null) after writing a 400 for an invalid request.
    /// </summary>
    public static async Task<(bool Ok, ITokenConstraint? Constraint)> TryBuildAsync(HttpContext ctx, ResponsesRequest req, ChatTemplateRenderer renderer)
    {
        string? type = FormatType(req);
        if (type is null or "text" or "json_object") return (true, null);
        if (type != "json_schema")
        {
            await WriteBadRequestAsync(ctx, "text.format.type must be \"text\", \"json_object\" or \"json_schema\".");
            return (false, null);
        }

        JsonElement format = req.Text!.Value.GetProperty("format");
        if (!format.TryGetProperty("schema", out JsonElement schema) || schema.ValueKind != JsonValueKind.Object)
        {
            await WriteBadRequestAsync(ctx, "text.format.type is \"json_schema\" but no schema was provided.");
            return (false, null);
        }
        if (renderer.Grammar is not { } vocab)
        {
            await WriteBadRequestAsync(ctx, "text.format json_schema requires a loaded model vocabulary, which isn't available for this engine.");
            return (false, null);
        }

        try
        {
            var schemaObject = ToolSchema.FromOpenAiFunction("_", schema).Arguments;
            return (true, new JsonSchemaOutputConstraint(vocab, schemaObject, false));
        }
        catch (ArgumentException ex)
        {
            await WriteBadRequestAsync(ctx, $"text.format.schema could not be compiled: {ex.Message}");
            return (false, null);
        }
    }

    private static string? FormatType(ResponsesRequest req)
    {
        if (req.Text is not { ValueKind: JsonValueKind.Object } text) return null;
        if (!text.TryGetProperty("format", out JsonElement format) || format.ValueKind != JsonValueKind.Object) return null;
        return format.TryGetProperty("type", out JsonElement type) && type.ValueKind == JsonValueKind.String ? type.GetString() : null;
    }

    private static async Task WriteBadRequestAsync(HttpContext ctx, string message)
    {
        ctx.Response.StatusCode = 400;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse("invalid_request_error", message), OpenTailStingrayJsonContext.Default.ErrorResponse),
            ctx.RequestAborted);
    }
}
