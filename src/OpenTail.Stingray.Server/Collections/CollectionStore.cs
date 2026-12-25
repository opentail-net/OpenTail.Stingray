using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Server.Endpoints;
using OpenTail.Stingray.Server.SavedCaches;

namespace OpenTail.Stingray.Server.Collections;

/// <summary>
/// The settings a collection was built with. The embedding model, its dimensions and the chunking are fixed at the first
/// document: a later document or query with other settings would compare vectors from different spaces.
/// </summary>
public sealed record CollectionHeader(
    string Name,
    DateTime CreatedUtc,
    string EmbeddingModelFile,
    long EmbeddingModelBytes,
    int Dimensions,
    int ChunkChars,
    int OverlapChars);

/// <summary>One chunk of one document with its embedding.</summary>
public sealed record CollectionChunk(string Document, int ChunkIndex, string Text, float[] Vector);

/// <summary>The chunks of one document, with their vectors, ready to store.</summary>
public sealed record CollectionDocumentChunks(string Document, IReadOnlyList<string> Texts, IReadOnlyList<float[]> Vectors);

/// <summary>A collection in memory: its settings and its chunks, in the order they were added.</summary>
public sealed class CollectionFile(CollectionHeader header, List<CollectionChunk> chunks)
{
    public CollectionHeader Header { get; } = header;

    public List<CollectionChunk> Chunks { get; } = chunks;

    /// <summary>The document names, in the order they first appear.</summary>
    public IReadOnlyList<string> Documents => Chunks.Select(c => c.Document).Distinct(StringComparer.Ordinal).ToArray();

    /// <summary>The chunks nearest a unit-length query, best first, as (chunk, cosine similarity).</summary>
    public List<(CollectionChunk Chunk, float Score)> Nearest(float[] query, int count) =>
        Chunks.Select(c => (Chunk: c, Score: Cosine(query, c.Vector)))
            .OrderByDescending(s => s.Score)
            .Take(count)
            .ToList();

    internal static float Cosine(float[] a, float[] b)
    {
        float dot = 0, na = 0, nb = 0;
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        return na == 0 || nb == 0 ? 0f : dot / (MathF.Sqrt(na) * MathF.Sqrt(nb));
    }
}

/// <summary>A collection file that cannot be read: damaged, truncated, or not a collection.</summary>
public sealed class CollectionFormatException(string message) : Exception(message);

/// <summary>A write refused because the collection was built with other settings, or a query uses another model.</summary>
public sealed class CollectionConflictException(string message) : Exception(message);

/// <summary>One collection in a listing. A damaged file has no <c>Header</c>; <c>Error</c> says what is wrong with it.</summary>
public sealed record CollectionSummary(string Name, CollectionHeader? Header, int Documents, int Chunks, string? Error = null);

/// <summary>
/// The document collections of one server (features plan 5.2): one <c>.stcol</c> file per collection. Layout, little-endian:
/// the 8 ASCII bytes <c>STCOLLEC</c>, an int32 format version, an int32 header length, the UTF-8 JSON header, an int32 chunk
/// count, then per chunk: an int32 length and the UTF-8 document name, an int32 chunk index, an int32 length and the UTF-8
/// text, and <c>Dimensions</c> float32 values. A write goes to <c>&lt;name&gt;.stcol.tmp</c> and is moved into place.
/// </summary>
public sealed class CollectionStore(IOptions<OpenTailStingrayServerOptions> options)
{
    public const string Extension = ".stcol";
    public const int FormatVersion = 1;

    private const int MaxHeaderBytes = 1 << 20;
    private const int MaxDimensions = 1 << 16;
    private static readonly byte[] Magic = "STCOLLEC"u8.ToArray();
    private readonly SemaphoreSlim _gate = new(1, 1);

    /// <summary>
    /// The folder the collections live in: <c>CollectionsDirectory</c> when set, otherwise <c>_collections</c> beside the model.
    /// Null when neither is configured.
    /// </summary>
    public string? DirectoryPath
    {
        get
        {
            OpenTailStingrayServerOptions o = options.Value;
            if (!string.IsNullOrWhiteSpace(o.CollectionsDirectory)) return Path.GetFullPath(o.CollectionsDirectory);
            if (string.IsNullOrWhiteSpace(o.ModelPath)) return null;
            string? modelFolder = Path.GetDirectoryName(Path.GetFullPath(o.ModelPath));
            return modelFolder is null ? null : Path.Combine(modelFolder, "_collections");
        }
    }

    /// <summary>A collection name: the same rule as a saved cache name.</summary>
    public static bool IsValidName(string? name) => SavedCacheStore.IsValidName(name);

    /// <summary>A document name: 1 to 256 characters with no control characters. It is a label, not a path.</summary>
    public static bool IsValidDocumentName(string? name) =>
        !string.IsNullOrWhiteSpace(name) && name.Length <= 256 && !name.Any(char.IsControl);

    /// <summary>Reads a collection. Null when no collection has this name. Throws <see cref="CollectionFormatException"/> when damaged.</summary>
    public async Task<CollectionFile?> ReadAsync(string name, CancellationToken ct = default)
    {
        string path = PathFor(RequireDirectory(), name);
        await _gate.WaitAsync(ct);
        try
        {
            return File.Exists(path) ? Parse(await File.ReadAllBytesAsync(path, ct)) : null;
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Lists every collection with its settings and counts. A damaged file is listed with its reason, so it cannot hide the
    /// others. The vectors are skipped, not read.
    /// </summary>
    public async Task<IReadOnlyList<CollectionSummary>> ListAsync(CancellationToken ct = default)
    {
        string? dir = DirectoryPath;
        if (dir is null || !Directory.Exists(dir)) return [];
        var list = new List<CollectionSummary>();
        await _gate.WaitAsync(ct);
        try
        {
            foreach (string file in Directory.EnumerateFiles(dir, "*" + Extension).OrderBy(f => f, StringComparer.Ordinal))
            {
                ct.ThrowIfCancellationRequested();
                string name = Path.GetFileNameWithoutExtension(file);
                try
                {
                    using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read);
                    (CollectionHeader header, List<CollectionChunk> chunks) = Read(stream, withVectors: false);
                    int documents = chunks.Select(c => c.Document).Distinct(StringComparer.Ordinal).Count();
                    list.Add(new CollectionSummary(name, header, documents, chunks.Count));
                }
                catch (Exception ex) when (ex is CollectionFormatException or IOException or UnauthorizedAccessException)
                {
                    // An I/O message can hold the full path, so only the kind of failure is reported.
                    list.Add(new CollectionSummary(name, null, 0, 0, ex is CollectionFormatException ? ex.Message : "the file could not be read"));
                }
            }
        }
        finally
        {
            _gate.Release();
        }
        return list;
    }

    /// <summary>
    /// Adds or replaces documents. Creates the collection on the first call. A document added again replaces its chunks.
    /// Throws <see cref="CollectionConflictException"/> when the collection was built with other settings.
    /// </summary>
    public async Task<CollectionFile> AddDocumentsAsync(
        string name, CollectionHeader settings, IReadOnlyList<CollectionDocumentChunks> documents, CancellationToken ct = default)
    {
        string path = PathFor(RequireDirectory(), name);
        await _gate.WaitAsync(ct);
        try
        {
            CollectionFile file;
            if (File.Exists(path))
            {
                file = Parse(await File.ReadAllBytesAsync(path, ct));
                CheckSettings(file.Header, settings);
            }
            else
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                file = new CollectionFile(settings with { Name = name, CreatedUtc = DateTime.UtcNow }, []);
            }

            foreach (CollectionDocumentChunks doc in documents)
                file.Chunks.RemoveAll(c => c.Document == doc.Document);
            foreach (CollectionDocumentChunks doc in documents)
                for (int i = 0; i < doc.Texts.Count; i++)
                    file.Chunks.Add(new CollectionChunk(doc.Document, i, doc.Texts[i], doc.Vectors[i]));

            await WriteFileAsync(path, file, ct);
            return file;
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>Deletes a collection. False when none has this name.</summary>
    public async Task<bool> DeleteAsync(string name, CancellationToken ct = default)
    {
        string path = PathFor(RequireDirectory(), name);
        await _gate.WaitAsync(ct);
        try
        {
            if (!File.Exists(path)) return false;
            File.Delete(path);
            return true;
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Removes one document's chunks. The result says whether the collection exists and whether the document was in it.
    /// </summary>
    public async Task<(bool CollectionFound, bool DocumentFound)> DeleteDocumentAsync(string name, string document, CancellationToken ct = default)
    {
        string path = PathFor(RequireDirectory(), name);
        await _gate.WaitAsync(ct);
        try
        {
            if (!File.Exists(path)) return (false, false);
            CollectionFile file = Parse(await File.ReadAllBytesAsync(path, ct));
            int removed = file.Chunks.RemoveAll(c => c.Document == document);
            if (removed == 0) return (true, false);
            await WriteFileAsync(path, file, ct);
            return (true, true);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Throws <see cref="CollectionConflictException"/> when a collection built with <paramref name="header"/>'s settings
    /// cannot be searched with the embedding model <paramref name="current"/> (another file, size or dimensions).
    /// </summary>
    public static void CheckModel(CollectionHeader header, CollectionEncoderIdentity current, int dimensions)
    {
        if (header.EmbeddingModelFile != current.ModelFile || header.EmbeddingModelBytes != current.ModelBytes)
            throw new CollectionConflictException(
                $"Collection '{header.Name}' was built with embedding model '{header.EmbeddingModelFile}', but the server now uses " +
                $"'{current.ModelFile}'. Vectors from different models cannot be compared: build a new collection.");
        if (header.Dimensions != dimensions)
            throw new CollectionConflictException(
                $"Collection '{header.Name}' has {header.Dimensions}-dimensional vectors; the model now gives {dimensions}.");
    }

    private static void CheckSettings(CollectionHeader existing, CollectionHeader incoming)
    {
        CheckModel(existing, new CollectionEncoderIdentity(incoming.EmbeddingModelFile, incoming.EmbeddingModelBytes), incoming.Dimensions);
        CheckChunking(existing, incoming.ChunkChars, incoming.OverlapChars);
    }

    /// <summary>Throws <see cref="CollectionConflictException"/> when documents cut to another size are to join a collection.</summary>
    public static void CheckChunking(CollectionHeader existing, int chunkChars, int overlapChars)
    {
        if (existing.ChunkChars != chunkChars || existing.OverlapChars != overlapChars)
            throw new CollectionConflictException(
                $"Collection '{existing.Name}' was chunked at {existing.ChunkChars} characters with {existing.OverlapChars} overlap; " +
                $"this document would use {chunkChars} and {overlapChars}. Chunking must match within a collection.");
    }

    private string RequireDirectory() =>
        DirectoryPath ?? throw new InvalidOperationException("No collections folder: set STINGRAY_COLLECTIONS_DIR, or STINGRAY_MODEL so _collections can sit beside the model.");

    private static string PathFor(string directory, string name)
    {
        // The name becomes a file name: refuse anything the endpoints would not have accepted, whatever the caller.
        if (!IsValidName(name)) throw new ArgumentException("Not a valid collection name.", nameof(name));
        return Path.Combine(directory, name + Extension);
    }

    private static async Task WriteFileAsync(string path, CollectionFile file, CancellationToken ct)
    {
        byte[] bytes = Serialize(file);
        string temp = path + ".tmp";
        try
        {
            await File.WriteAllBytesAsync(temp, bytes, ct);
            OpenTail.Stingray.Core.AtomicFile.Replace(temp, path);
        }
        catch
        {
            SavedCacheFile.TryDelete(temp);
            throw;
        }
    }

    internal static byte[] Serialize(CollectionFile file)
    {
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(file.Header, OpenTailStingrayJsonContext.Default.CollectionHeader);
        using var ms = new MemoryStream();
        using (var w = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(Magic);
            w.Write(FormatVersion);
            w.Write(json.Length);
            w.Write(json);
            w.Write(file.Chunks.Count);
            foreach (CollectionChunk c in file.Chunks)
            {
                if (c.Vector.Length != file.Header.Dimensions)
                    throw new InvalidOperationException($"A chunk has {c.Vector.Length} values; the collection has {file.Header.Dimensions}.");
                byte[] doc = Encoding.UTF8.GetBytes(c.Document);
                w.Write(doc.Length);
                w.Write(doc);
                w.Write(c.ChunkIndex);
                byte[] text = Encoding.UTF8.GetBytes(c.Text);
                w.Write(text.Length);
                w.Write(text);
                foreach (float v in c.Vector) w.Write(v);
            }
        }
        return ms.ToArray();
    }

    internal static CollectionFile Parse(byte[] bytes)
    {
        using var ms = new MemoryStream(bytes, writable: false);
        (CollectionHeader header, List<CollectionChunk> chunks) = Read(ms, withVectors: true);
        return new CollectionFile(header, chunks);
    }

    /// <summary>Reads a collection. Without vectors, the chunks carry no text and an empty vector: enough to count them.</summary>
    private static (CollectionHeader Header, List<CollectionChunk> Chunks) Read(Stream stream, bool withVectors)
    {
        using var r = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        try
        {
            if (stream.Length < 16 || !r.ReadBytes(8).AsSpan().SequenceEqual(Magic))
                throw new CollectionFormatException("not a collection file (the magic bytes are wrong)");
            int version = r.ReadInt32();
            if (version != FormatVersion)
                throw new CollectionFormatException($"written by format version {version}; this server reads version {FormatVersion}");

            int headerLength = Length(r, MaxHeaderBytes);
            CollectionHeader header = JsonSerializer.Deserialize(r.ReadBytes(headerLength), OpenTailStingrayJsonContext.Default.CollectionHeader)
                ?? throw new CollectionFormatException("the header is empty");
            if (header.Dimensions <= 0 || header.Dimensions > MaxDimensions)
                throw new CollectionFormatException("the header's dimensions are out of range");

            int count = r.ReadInt32();
            if (count < 0) throw new CollectionFormatException("the chunk count is negative");
            var chunks = new List<CollectionChunk>();
            for (int i = 0; i < count; i++)
            {
                string doc = Encoding.UTF8.GetString(r.ReadBytes(Length(r, stream.Length)));
                int index = r.ReadInt32();
                int textLength = Length(r, stream.Length);
                string text = "";
                if (withVectors) text = Encoding.UTF8.GetString(r.ReadBytes(textLength));
                else stream.Seek(textLength, SeekOrigin.Current);
                if (stream.Length - stream.Position < 4L * header.Dimensions)
                    throw new CollectionFormatException("truncated: a chunk's vector runs past the end of the file");
                if (!withVectors)
                {
                    stream.Seek(4L * header.Dimensions, SeekOrigin.Current);
                    chunks.Add(new CollectionChunk(doc, index, text, []));
                    continue;
                }
                var vector = new float[header.Dimensions];
                for (int j = 0; j < vector.Length; j++) vector[j] = r.ReadSingle();
                chunks.Add(new CollectionChunk(doc, index, text, vector));
            }
            if (stream.Position != stream.Length) throw new CollectionFormatException("trailing bytes after the last chunk");
            return (header, chunks);
        }
        catch (JsonException)
        {
            throw new CollectionFormatException("the header is not valid JSON (the file is damaged)");
        }
        catch (EndOfStreamException ex)
        {
            throw new CollectionFormatException("truncated: the file ends inside a chunk: " + ex.Message);
        }
    }

    private static int Length(BinaryReader r, long limit)
    {
        int n = r.ReadInt32();
        if (n < 0 || n > limit || n > r.BaseStream.Length - r.BaseStream.Position)
            throw new CollectionFormatException("a length in the file is out of range (the file is damaged)");
        return n;
    }
}
