using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using OpenTail.Stingray.Vision;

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

    /// <summary>Ends every result: the model never sees the picture, and used to assure the user of changes that had not happened (2026-12-22).</summary>
    internal const string NotSeenNote =
        " The user sees the picture; you do not. Say what you asked for, not how it turned out, and do not claim that the change worked.";

    /// <summary>Default and largest side length, in pixels. Sides must be multiples of 64 between 256 and 1024, which every image family can draw.</summary>
    internal const int DefaultSide = 512;

    private const int MinSide = 256;
    private const int MaxSide = 1024;

    private static readonly JsonElement s_schema = JsonDocument.Parse("""
        {"type":"object","properties":{
          "prompt":{"type":"string","description":"What to draw."},
          "size":{"type":"string","description":"Width x height in pixels, each a multiple of 64 from 256 to 1024, for example 512x512. Default 512x512."},
          "seed":{"type":"integer","description":"Optional seed; the same seed and prompt give the same picture."}},
          "required":["prompt"]}
        """).RootElement.Clone();

    public string Name => SourceName;

    /// <summary>A picture takes one to two minutes on integrated graphics and longer on a processor (a FLUX.2 Klein edit beside Qwen4: four and a half), more behind other pictures.</summary>
    public TimeSpan LongestCall => TimeSpan.FromMinutes(30);

    /// <summary>The tool that changes a picture the user attached (features plan 6.2).</summary>
    public const string EditToolName = "edit_image";

    private static readonly JsonElement s_editSchema = JsonDocument.Parse("""
        {"type":"object","properties":{
          "prompt":{"type":"string","description":"What to change in the attached picture, for example: make it night, with the street lamps on."},
          "strength":{"type":"number","description":"How far the picture may change, from 0 (hardly) to 1 (a new picture). Default 0.75."},
          "picture":{"type":"integer","description":"Which attached picture, counted from 1 in the order the user sent them. Default: the latest one."}},
          "required":["prompt"]}
        """).RootElement.Clone();

    public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
        Task.FromResult<IReadOnlyList<ServerToolDefinition>>(
        [
            new ServerToolDefinition(ToolName, "Draws one picture from a text prompt. The picture is shown to the user.", s_schema),
            new ServerToolDefinition(EditToolName,
                "Edits the picture the user attached, under the prompt. Call it whenever the user asks for a change to that picture, "
                + "such as a different time of day, a colour, a style, or something added or removed. Do not describe a change you did not make with this tool.",
                s_editSchema),
        ]);

    public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
    {
        if (tool == EditToolName) return await EditAttachedAsync(arguments, ct);
        if (tool != ToolName) return "Error: unknown tool '" + tool + "'.";

        string prompt = arguments.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
        if (prompt.Trim().Length == 0) return "Error: prompt is required.";

        if (!TryParseSize(arguments, out int width, out int height, out string? sizeError))
            return "Error: " + sizeError;

        int seed = arguments.TryGetProperty("seed", out var s) && s.TryGetInt32(out int seedValue) ? seedValue : -1;

        // No image model configured, or one that cannot run: throws, and the tool loop turns that into the tool's error result.
        var (drawWidth, drawHeight, secondPass) = images.UsualSecondPass(width, height);
        var pictures = await images.GenerateAsync(prompt, null, drawWidth, drawHeight, 1, seed, steps: -1, guidance: -1f, ct, secondPass);
        (width, height) = secondPass is null ? (drawWidth, drawHeight) : secondPass.SizeFor(drawWidth, drawHeight);
        var collected = ImageAttachments.Current;
        if (collected is null) return $"image generated, {width}x{height}." + NotSeenNote;
        lock (collected)
        {
            collected.AddRange(pictures);
            return $"image {collected.Count} generated, {width}x{height}." + NotSeenNote;
        }
    }

    /// <summary>
    /// Edits a picture the user attached, read at its own size, under the prompt: the one the call names, else the latest, since a request
    /// carries the pictures of the whole conversation. The edited picture goes to the answer like a generated one (features plan 6.2).
    /// </summary>
    private async Task<string> EditAttachedAsync(JsonElement arguments, CancellationToken ct)
    {
        string prompt = arguments.TryGetProperty("prompt", out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
        if (prompt.Trim().Length == 0) return "Error: prompt is required.";

        float strength = 0.75f;
        if (arguments.TryGetProperty("strength", out var s))
        {
            if (s.ValueKind != JsonValueKind.Number || !s.TryGetSingle(out strength) || strength < 0f || strength > 1f)
                return "Error: strength must be a number from 0 to 1.";
        }

        var attached = ImageAttachments.Input;
        if (attached.Count == 0) return "Error: no picture is attached to edit. Ask the user to attach one.";

        int picture = attached.Count;
        if (arguments.TryGetProperty("picture", out var which)
            && (which.ValueKind != JsonValueKind.Number || !which.TryGetInt32(out picture) || picture < 1 || picture > attached.Count))
            return $"Error: picture must be a whole number from 1 to {attached.Count}.";

        byte[] rgb;
        int width;
        int height;
        try
        {
            using var stream = new MemoryStream(attached[picture - 1]);
            rgb = OpenTail.Stingray.Vision.ImageIO.LoadRgb(stream, out width, out height);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return "Error: the attached picture could not be read.";
        }
        if (!EditPicture.TryFit(rgb, width, height, out rgb, out width, out height, out string? sizeError))
            return "Error: " + sizeError;

        // No image model, or a family that cannot edit: throws, and the tool loop turns that into the tool's error result.
        byte[] edited = await images.EditAsync(prompt, rgb, width, height, strength, -1, -1, -1f, ct);
        var collected = ImageAttachments.Current;
        if (collected is null) return $"image edited, {width}x{height}." + NotSeenNote;
        lock (collected)
        {
            collected.Add(edited);
            return $"image {collected.Count} edited, {width}x{height}." + NotSeenNote;
        }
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
            error = $"size must be WIDTHxHEIGHT with both sides multiples of 64 between {MinSide} and {MaxSide} (got '{text}').";
            return false;
        }
        return true;
    }

    private static bool IsValidSide(int side) => side is >= MinSide and <= MaxSide && side % 64 == 0;
}

/// <summary>One picture of a streamed answer, sent as a <c>stingray_image</c> event after the text: its position, MIME type and base64 bytes.</summary>
public sealed record ChatImageEvent(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("mime_type")] string MimeType,
    [property: JsonPropertyName("base64")] string Base64);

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
    private static readonly AsyncLocal<List<byte[]>?> s_input = new();

    /// <summary>The pictures collected for the running request, or null outside a request that collects them.</summary>
    public static List<byte[]>? Current => s_current.Value;

    /// <summary>The pictures the request's user attached (PNG or JPEG bytes), for the edit tool. Empty when none.</summary>
    public static IReadOnlyList<byte[]> Input => s_input.Value ?? [];

    /// <summary>
    /// Starts collecting for the running request, with the pictures the user attached. Disposing restores whatever was collecting before.
    /// </summary>
    public static IDisposable Begin(IEnumerable<byte[]>? input = null)
    {
        var previousCurrent = s_current.Value;
        var previousInput = s_input.Value;
        s_current.Value = [];
        s_input.Value = input is null ? null : [.. input];
        return new Scope(previousCurrent, previousInput);
    }

    private sealed class Scope(List<byte[]>? previousCurrent, List<byte[]>? previousInput) : IDisposable
    {
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            s_current.Value = previousCurrent;
            s_input.Value = previousInput;
        }
    }
}
