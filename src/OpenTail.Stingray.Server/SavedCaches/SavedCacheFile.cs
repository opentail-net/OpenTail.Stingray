using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;

namespace OpenTail.Stingray.Server.SavedCaches;

/// <summary>
/// The JSON header of one saved document cache (source-generated, serialized snake_case). It carries what a load must
/// check before the state is handed to the engine: the model file, the chat template and the tokenizer.
/// </summary>
public sealed record SavedCacheHeader(
    string Name,
    DateTime CreatedUtc,
    string ModelFileName,
    long ModelFileSize,
    string ModelHeaderSha256,
    string TemplateSha256,
    string? TokenizerSha256,
    int TokenCount,
    long StateLength,
    string StateSha256);

/// <summary>A saved cache file that cannot be used: damaged, truncated, or written by another format version.</summary>
public sealed class SavedCacheException(string message) : Exception(message);

/// <summary>What <see cref="SavedCacheFile.ReadAsync"/> returns: the header, the tokens, and the state when it was asked for.</summary>
public sealed record SavedCacheContents(SavedCacheHeader Header, int[] Tokens, byte[]? State);

/// <summary>
/// One saved document cache on disk. Layout, little-endian: the 8 ASCII bytes <c>STGCACHE</c>, an int32 format version,
/// an int32 header length, the UTF-8 JSON header, <c>TokenCount</c> int32 tokens, then <c>StateLength</c> bytes of engine
/// state. A file is written to <c>&lt;name&gt;.stgcache.tmp</c> and moved into place, so a crash mid-write never leaves a
/// half-written file under the real name.
/// </summary>
public static class SavedCacheFile
{
    /// <summary>The only format version this build writes and reads.</summary>
    public const int FormatVersion = 1;

    /// <summary>File extension of a saved cache. The temporary name adds <c>.tmp</c>.</summary>
    public const string Extension = ".stgcache";

    private const int MaxHeaderBytes = 1 << 20;
    private const int PrefixBytes = 16; // magic (8) + format version (4) + header length (4)
    private const int MaxTokens = int.MaxValue / 4;
    private static readonly byte[] Magic = "STGCACHE"u8.ToArray();

    /// <summary>
    /// Writes a cache file. The counts and the state hash are computed here, so the caller supplies only the identity and
    /// name fields. Returns the header as written.
    /// </summary>
    public static async Task<SavedCacheHeader> WriteAsync(
        string path, SavedCacheHeader header, int[] tokens, byte[] state, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(state);
        var written = header with { TokenCount = tokens.Length, StateLength = state.LongLength, StateSha256 = Sha256Hex(state) };
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(written, OpenTailStingrayJsonContext.Default.SavedCacheHeader);
        byte[] tokenBytes = new byte[tokens.Length * 4];
        for (int i = 0; i < tokens.Length; i++)
            BinaryPrimitives.WriteInt32LittleEndian(tokenBytes.AsSpan(i * 4), tokens[i]);

        string temp = path + ".tmp";
        try
        {
            await using (var fs = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16, FileOptions.Asynchronous))
            {
                byte[] prefix = new byte[PrefixBytes];
                Magic.CopyTo(prefix, 0);
                BinaryPrimitives.WriteInt32LittleEndian(prefix.AsSpan(8), FormatVersion);
                BinaryPrimitives.WriteInt32LittleEndian(prefix.AsSpan(12), json.Length);
                await fs.WriteAsync(prefix, ct);
                await fs.WriteAsync(json, ct);
                await fs.WriteAsync(tokenBytes, ct);
                await fs.WriteAsync(state, ct);
            }
            File.Move(temp, path, overwrite: true);
        }
        catch
        {
            TryDelete(temp);
            throw;
        }
        return written;
    }

    /// <summary>
    /// Reads a cache file. Verifies the magic, the format version, the header, the exact file length and, when
    /// <paramref name="includeState"/> is set, the SHA-256 of the state. Throws <see cref="SavedCacheException"/> with the
    /// reason when the file cannot be used.
    /// </summary>
    public static async Task<SavedCacheContents> ReadAsync(string path, bool includeState, CancellationToken ct = default)
    {
        await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16,
            FileOptions.Asynchronous | FileOptions.SequentialScan);
        long length = fs.Length;
        if (length < PrefixBytes)
            throw new SavedCacheException("the file is too short to be a saved cache");

        byte[] prefix = new byte[PrefixBytes];
        await fs.ReadExactlyAsync(prefix, ct);
        if (!prefix.AsSpan(0, 8).SequenceEqual(Magic.AsSpan()))
            throw new SavedCacheException("not a saved document cache (the magic bytes are wrong)");
        int version = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(8));
        if (version != FormatVersion)
            throw new SavedCacheException($"written by format version {version}; this server reads version {FormatVersion}");
        int headerLength = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(12));
        if (headerLength <= 0 || headerLength > MaxHeaderBytes || PrefixBytes + headerLength > length)
            throw new SavedCacheException("the header length is out of range");

        byte[] json = new byte[headerLength];
        await fs.ReadExactlyAsync(json, ct);
        SavedCacheHeader header;
        try
        {
            header = JsonSerializer.Deserialize(json, OpenTailStingrayJsonContext.Default.SavedCacheHeader)
                ?? throw new SavedCacheException("the header is empty");
        }
        catch (JsonException ex)
        {
            throw new SavedCacheException("the header is not valid JSON: " + ex.Message);
        }
        if (header.TokenCount < 0 || header.TokenCount > MaxTokens || header.StateLength < 0 || header.StateLength > int.MaxValue)
            throw new SavedCacheException("the header's token or state length is out of range");

        long expected = PrefixBytes + headerLength + 4L * header.TokenCount + header.StateLength;
        if (length != expected)
            throw new SavedCacheException(
                $"the file is {length} bytes but its header describes {expected} bytes (truncated or damaged)");

        byte[] tokenBytes = new byte[4 * header.TokenCount];
        await fs.ReadExactlyAsync(tokenBytes, ct);
        var tokens = new int[header.TokenCount];
        for (int i = 0; i < tokens.Length; i++)
            tokens[i] = BinaryPrimitives.ReadInt32LittleEndian(tokenBytes.AsSpan(i * 4));

        if (!includeState)
            return new SavedCacheContents(header, tokens, null);

        byte[] state = new byte[header.StateLength];
        await fs.ReadExactlyAsync(state, ct);
        if (!string.Equals(Sha256Hex(state), header.StateSha256, StringComparison.OrdinalIgnoreCase))
            throw new SavedCacheException("the state checksum does not match: the file is damaged");
        return new SavedCacheContents(header, tokens, state);
    }

    /// <summary>Lower-case hex SHA-256 of <paramref name="data"/>.</summary>
    internal static string Sha256Hex(ReadOnlySpan<byte> data) =>
        Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();

    /// <summary>Deletes a file if it exists; a failure leaves it for the next start to report.</summary>
    internal static void TryDelete(string path)
    {
        try
        {
            if (File.Exists(path)) File.Delete(path);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
