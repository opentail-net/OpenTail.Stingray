using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// Reads a JSON request body that carries text, and names the encoding when the body is not UTF-8. Windows PowerShell 5.1
/// sends a string body without a charset, encoded as Latin-1, so any non-ASCII character arrives as bytes that are not UTF-8.
/// The generic reader then fails at the first such string with a message about that value, which reads like a schema error.
/// A body that declares a charset other than UTF-8 is read exactly as before, and an empty body reads as null, as before.
/// </summary>
internal static class JsonRequestReader
{
    /// <summary>The 400 message for a body that is not valid UTF-8. It names the fix, because the cause is the client's encoding.</summary>
    public const string NotUtf8Message =
        "The request body is not valid UTF-8. Send the JSON encoded as UTF-8 with Content-Type application/json; charset=utf-8. " +
        "Windows PowerShell 5.1 encodes a string body as Latin-1 (pass [Text.Encoding]::UTF8.GetBytes(...) as the body), so use pwsh 7 or byte bodies.";

    private static readonly UTF8Encoding StrictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    /// <summary>
    /// Deserialises the request body. Throws <see cref="JsonException"/> with <see cref="NotUtf8Message"/> when a body with no
    /// charset or a UTF-8 charset is not valid UTF-8, so the caller's existing JSON error branch returns it as the 400 message.
    /// </summary>
    public static async Task<T?> ReadAsync<T>(HttpContext ctx, JsonTypeInfo<T> info)
    {
        if (DeclaresOtherCharset(ctx.Request.ContentType))
            return await ctx.Request.ReadFromJsonAsync(info, ctx.RequestAborted);

        using var buffer = new MemoryStream();
        await ctx.Request.Body.CopyToAsync(buffer, ctx.RequestAborted);
        byte[] bytes = buffer.GetBuffer();
        int length = (int)buffer.Length;
        if (length == 0) return default;

        try
        {
            StrictUtf8.GetCharCount(bytes, 0, length);
        }
        catch (DecoderFallbackException)
        {
            throw new JsonException(NotUtf8Message);
        }
        return JsonSerializer.Deserialize(new ReadOnlySpan<byte>(bytes, 0, length), info);
    }

    /// <summary>True when the Content-Type names a charset that is not UTF-8.</summary>
    internal static bool DeclaresOtherCharset(string? contentType)
    {
        if (string.IsNullOrEmpty(contentType)) return false;
        int at = contentType.IndexOf("charset=", StringComparison.OrdinalIgnoreCase);
        if (at < 0) return false;
        string charset = contentType[(at + "charset=".Length)..].Split(';')[0].Trim().Trim('"');
        return !charset.Equals("utf-8", StringComparison.OrdinalIgnoreCase) && !charset.Equals("utf8", StringComparison.OrdinalIgnoreCase);
    }
}
