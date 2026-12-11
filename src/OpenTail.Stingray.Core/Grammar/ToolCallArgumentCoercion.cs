using System.Globalization;
using System.Text.Json;

namespace OpenTail.Stingray.Core.Grammar;

/// <summary>
/// Gives parsed tool-call arguments the JSON types their schema declares. Qwen's XML call form
/// (<c>&lt;parameter=K&gt;V&lt;/parameter&gt;</c>) carries every value as text, so without this an
/// integer arrives as <c>"3"</c> and an array as the string <c>"[{...}]"</c>, which clients that
/// read <c>arguments</c> as JSON then see as strings. llama.cpp's Qwen3-Coder parser does the same
/// conversion: a value whose declared type is not string is read as JSON.
///
/// <para>
/// Only text is converted, and only when it reads cleanly as the declared type; anything else is
/// left as it was so <see cref="ToolCallArgumentValidator"/> still reports it. String-typed and
/// untyped (<see cref="JsonSchemaKind.Any"/>) values are never touched.
/// </para>
/// </summary>
public static class ToolCallArgumentCoercion
{
    /// <summary>The call with its arguments converted to the types <paramref name="schema"/> declares.</summary>
    public static ParsedToolCall Coerce(ParsedToolCall call, ToolSchema schema)
    {
        ArgumentNullException.ThrowIfNull(schema);
        if (!string.Equals(call.Name, schema.Name, StringComparison.Ordinal)) return call;
        return call with { Arguments = CoerceObject(call.Arguments, schema.Arguments) };
    }

    private static Dictionary<string, object?> CoerceObject(IReadOnlyDictionary<string, object?> value, ToolSchemaObject shape)
    {
        var declared = new Dictionary<string, ToolSchemaNode>(StringComparer.Ordinal);
        foreach (var p in shape.Properties) declared[p.Name] = p.Value;

        var result = new Dictionary<string, object?>(value.Count, StringComparer.Ordinal);
        foreach (var (key, v) in value)
            result[key] = declared.TryGetValue(key, out var node) ? CoerceValue(v, node) : v;
        return result;
    }

    private static object? CoerceValue(object? value, ToolSchemaNode node)
    {
        switch (node.Kind)
        {
            case JsonSchemaKind.Integer when value is string s:
                return long.TryParse(s.Trim(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long l) ? l : value;

            case JsonSchemaKind.Number when value is string s:
            {
                string t = s.Trim();
                if (long.TryParse(t, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long nl)) return nl;
                return double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && double.IsFinite(d)
                    ? d : value;
            }

            // Qwen4 writes Python-style True/False (seen 2026-12-11); llama.cpp's grammar forces the
            // JSON spelling, so accept any letter case here.
            case JsonSchemaKind.Boolean when value is string s:
                return s.Trim().ToLowerInvariant() switch { "true" => true, "false" => false, _ => value };

            case JsonSchemaKind.Null when value is string s:
                return s.Trim() == "null" ? null : value;

            case JsonSchemaKind.Array:
            {
                object? model = value is string s && ParseJson(s) is List<object?> parsedList ? parsedList : value;
                if (model is List<object?> items && node.Items is { } itemNode)
                    return items.Select(i => CoerceValue(i, itemNode)).ToList();
                return model;
            }

            case JsonSchemaKind.Object:
            {
                object? model = value is string s && ParseJson(s) is Dictionary<string, object?> parsedDict ? parsedDict : value;
                if (model is Dictionary<string, object?> dict && node.Object is { } shape)
                    return CoerceObject(dict, shape);
                return model;
            }

            default:
                return value;
        }
    }

    /// <summary>The JSON value <paramref name="text"/> holds, or null when it is not JSON.</summary>
    private static object? ParseJson(string text)
    {
        try
        {
            using var doc = JsonDocument.Parse(text);
            return ToolCallParseHelpers.JsonElementToObject(doc.RootElement);
        }
        catch (JsonException)
        {
            return null;
        }
    }
}
