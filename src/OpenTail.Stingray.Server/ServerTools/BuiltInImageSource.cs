using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace OpenTail.Stingray.Server;

/// <summary>
/// The built-in image tool (features plan 1.1): <c>generate_image(prompt, size?, seed?)</c>, run by the server with the image
/// route's model. It is offered under the source name <c>builtin</c>, so a request opts in with <c>"stingray_tools": ["builtin"]</c>
/// or the server default <c>STINGRAY_SERVER_TOOLS=builtin</c>. The picture goes to the client, not to the model: the model reads
/// a short text result, and the picture is collected for the answer (<see cref="ImageAttachments"/>).
/// </summary>
public sealed class BuiltInImageSource(ServerImageGenerator images) : IServerToolSource
{
    /// <summary>The source name a request selects.</summary>
    public const string SourceName = "builtin";

    /// <summary>The tool the model calls.</summary>
    public const string ToolName = "generate_image";

    /// <summary>Default and largest side length, in pixels. Sides must be multiples of 8 between 64 and 1024.</summary>
    internal const int DefaultSide = 512;

    private const int MinSide = 64;
    private const int MaxSide = 1024;

    private static readonly JsonElement s_schema = JsonDocument.Parse("""
        {"type":"object","properties":{
          "prompt":{"type":"string","description":"What to draw."},
          "size":{"type":"string","description":"Width x height in pixels, for example 512x512. Default 512x512."},
          "seed":{"type":"integer","description":"Optional seed; the same seed and prompt give the same picture."}},
          "required":["prompt"]}
        """).RootElement.Clone();

    public string Name => SourceName;

    public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
        Task.FromResult<IReadOnlyList<ServerToolDefinition>>(
            [new ServerToolDefinition(ToolName, "Draws one picture from a text prompt. The picture is shown to the user.", s_schema)]);

    public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
    {
        if (tool != ToolName) return "Error: unknown tool '" + tool + "'.";

        string prompt = arguments.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
        if (prompt.Trim().Length == 0) return "Error: prompt is required.";

        if (!TryParseSize(arguments, out int width, out int height, out string? sizeError))
            return "Error: " + sizeError;

        int seed = arguments.TryGetProperty("seed", out var s) && s.TryGetInt32(out int seedValue) ? seedValue : -1;

        // No image model configured, or one that cannot run: throws, and the tool loop turns that into the tool's error result.
        var pictures = await images.GenerateAsync(prompt, null, width, height, 1, seed, steps: -1, guidance: -1f, ct);
        var collected = ImageAttachments.Current;
        if (collected is null) return $"image generated, {width}x{height}";
        collected.AddRange(pictures);
        return $"image {collected.Count} generated, {width}x{height}";
    }

    /// <summary>Reads <c>size</c> as <c>WIDTHxHEIGHT</c>; absent means 512x512.</summary>
    internal static bool TryParseSize(JsonElement arguments, out int width, out int height, out string? error)
    {
        width = height = DefaultSide;
        error = null;
        if (!arguments.TryGetProperty("size", out var sizeEl) || sizeEl.ValueKind != JsonValueKind.String) return true;

        string text = sizeEl.GetString() ?? "";
        string[] parts = text.Split(['x', 'X', '*'], StringSplitOptions.TrimEntries);
        if (parts.Length != 2
            || !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out width)
            || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out height)
            || !IsValidSide(width) || !IsValidSide(height))
        {
            width = height = DefaultSide;
            error = $"size must be WIDTHxHEIGHT with both sides multiples of 8 between {MinSide} and {MaxSide} (got '{text}').";
            return false;
        }
        return true;
    }

    private static bool IsValidSide(int side) => side is >= MinSide and <= MaxSide && side % 8 == 0;
}

/// <summary>One picture in an answer: its MIME type and the bytes as base64.</summary>
public sealed record ChatImageResponse(
    [property: JsonPropertyName("mime_type")] string MimeType,
    [property: JsonPropertyName("base64")] string Base64);

/// <summary>
/// The pictures a request's tool calls made, collected for the answer. A request sets the collector with <see cref="Begin"/>;
/// tools add to <see cref="Current"/>. <see cref="AsyncLocal{T}"/> keeps one request's pictures out of another's.
/// </summary>
public static class ImageAttachments
{
    private static readonly AsyncLocal<List<byte[]>?> s_current = new();

    /// <summary>The pictures collected for the running request, or null outside a request that collects them.</summary>
    public static List<byte[]>? Current => s_current.Value;

    /// <summary>Starts collecting for the running request. Disposing restores whatever was collecting before.</summary>
    public static IDisposable Begin()
    {
        var previous = s_current.Value;
        s_current.Value = [];
        return new Scope(previous);
    }

    private sealed class Scope(List<byte[]>? previous) : IDisposable
    {
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            s_current.Value = previous;
        }
    }
}
