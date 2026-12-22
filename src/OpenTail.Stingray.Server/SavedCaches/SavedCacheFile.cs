using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using OpenTail.Stingray.Engine;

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

/// <summary>
/// What <see cref="SavedCacheFile.ReadAsync"/> returns: the header, the tokens, and the state when it was asked for. The state
/// is read from the file as the engine asks for it (<see cref="SavedStateBody.OpenRead"/>), so it is not held in memory here.
/// </summary>
public sealed record SavedCacheContents(SavedCacheHeader Header, int[] Tokens, SavedStateBody? State);

/// <summary>
/// One saved document cache on disk. Layout, little-endian: the 8 ASCII bytes <c>STGCACHE</c>, an int32 format version,
/// an int32 header length, the UTF-8 JSON header, <c>TokenCount</c> int32 tokens, then <c>StateLength</c> bytes of engine
/// state. A file is written to <c>&lt;name&gt;.stgcache.tmp</c> and moved into place, so a crash mid-write never leaves a
/// half-written file under the real name. The state is streamed both ways, so its size is not limited by one array.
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
    private const int HashChunkBytes = 1 << 20;
    private static readonly byte[] Magic = "STGCACHE"u8.ToArray();

    /// <summary>
    /// Writes a cache file. The state is written twice: first through a hashing sink, to put its SHA-256 in the header
    /// (which comes before the state), then to the file. Neither pass makes a buffer the size of the state. The counts and
    /// the state hash are computed here, so the caller supplies only the identity and name fields. Returns the header as
    /// written.
    /// </summary>
    public static async Task<SavedCacheHeader> WriteAsync(
        string path, SavedCacheHeader header, int[] tokens, SavedStateBody state, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(state);
        long stateLength = state.Length;
        if (stateLength < 0) throw new ArgumentException("A state cannot have a negative length.", nameof(state));

        string stateSha = await Task.Run(() => HashState(state, stateLength), ct);
        var written = header with { TokenCount = tokens.Length, StateLength = stateLength, StateSha256 = stateSha };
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
                await Task.Run(() => WriteState(state, stateLength, fs), ct);
            }
            OpenTail.Stingray.Core.AtomicFile.Replace(temp, path);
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
    /// <paramref name="includeState"/> is set, the SHA-256 of the state (read in chunks, so no buffer the size of the state
    /// is made). The returned state reads from the file when the engine opens it. Throws <see cref="SavedCacheException"/>
    /// with the reason when the file cannot be used.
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
        if (header.TokenCount < 0 || header.TokenCount > MaxTokens || header.StateLength < 0)
            throw new SavedCacheException("the header's token or state length is out of range");
        if (header.StateLength > length)
            throw new SavedCacheException(
                $"the file is {length} bytes but its header describes a state of {header.StateLength} bytes (truncated or damaged)");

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

        long stateOffset = fs.Position;
        string actual = await HashRegionAsync(fs, header.StateLength, ct);
        if (!string.Equals(actual, header.StateSha256, StringComparison.OrdinalIgnoreCase))
            throw new SavedCacheException("the state checksum does not match: the file is damaged");
        var state = new FileSavedStateBody(path, stateOffset, header.StateLength, length, File.GetLastWriteTimeUtc(path));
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

    /// <summary>SHA-256 of the state as the engine writes it, through a hashing sink (nothing is stored).</summary>
    private static string HashState(SavedStateBody state, long expectedLength)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var sink = new HashingSink(hash);
        state.WriteTo(sink);
        if (sink.Written != expectedLength)
            throw new InvalidOperationException($"The state wrote {sink.Written} bytes, not its declared {expectedLength}.");
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>Writes the state to the file and checks it wrote exactly the declared length.</summary>
    private static void WriteState(SavedStateBody state, long expectedLength, FileStream fs)
    {
        long start = fs.Position;
        state.WriteTo(fs);
        if (fs.Position - start != expectedLength)
            throw new InvalidOperationException($"The state wrote {fs.Position - start} bytes, not its declared {expectedLength}.");
    }

    /// <summary>SHA-256 of the next <paramref name="count"/> bytes of the file, read in chunks.</summary>
    private static async Task<string> HashRegionAsync(FileStream fs, long count, CancellationToken ct)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[HashChunkBytes];
        long left = count;
        while (left > 0)
        {
            int n = (int)Math.Min(buffer.Length, left);
            await fs.ReadExactlyAsync(buffer.AsMemory(0, n), ct);
            hash.AppendData(buffer, 0, n);
            left -= n;
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>A write-only stream that hashes what it is given and stores none of it.</summary>
    private sealed class HashingSink(IncrementalHash hash) : Stream
    {
        /// <summary>Bytes given so far.</summary>
        public long Written { get; private set; }

        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

        public override void Write(ReadOnlySpan<byte> buffer)
        {
            hash.AppendData(buffer);
            Written += buffer.Length;
        }
    }
}
