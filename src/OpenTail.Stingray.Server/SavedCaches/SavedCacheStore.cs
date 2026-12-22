using System.Text.RegularExpressions;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Server.SavedCaches;

/// <summary>A cache file as listed: its header when it can be read, whether this server can load it, and why not.</summary>
public sealed record SavedCacheEntry(string Name, long Bytes, SavedCacheHeader? Header, bool Loaded, bool Compatible, string? Reason);

/// <summary>A save refused because the caches would exceed <see cref="OpenTailStingrayServerOptions.CacheMaxGb"/>.</summary>
public sealed class SavedCacheBudgetException(string message) : Exception(message);

/// <summary>
/// The saved document caches in one directory. Singleton. Read, write and delete run one at a time, because a state is
/// large and the directory is shared. The store also remembers which caches this process has pinned in the engine.
/// </summary>
public sealed partial class SavedCacheStore
{
    private const long BytesPerGb = 1L << 30;

    // Allowance for a cache file's JSON header when the budget is checked before the file is written.
    private const int HeaderAllowanceBytes = 4096;

    private readonly IOptions<OpenTailStingrayServerOptions> _options;
    private readonly SemaphoreSlim _fileGate = new(1, 1);
    private readonly object _stateLock = new();
    private readonly HashSet<string> _loaded = new(StringComparer.Ordinal);
    private SavedCacheIdentity? _identity;

    // Set when the startup autoload has finished: loaded, skipped, or failed. A chat request waits for it (WaitForAutoLoadAsync),
    // because a question that names a cached document sent while its load is still running would re-read the document.
    private readonly TaskCompletionSource _autoLoadFinished = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public SavedCacheStore(IOptions<OpenTailStingrayServerOptions> options) => _options = options;

    /// <summary>Called by the startup autoloader when it has finished, whatever the outcome.</summary>
    internal void MarkAutoLoadFinished() => _autoLoadFinished.TrySetResult();

    /// <summary>
    /// Waits for the startup autoload to finish, for at most <paramref name="timeout"/>. Returns true when it has finished, false
    /// when the wait timed out (the request then goes ahead, as it did before this wait existed).
    /// </summary>
    public async Task<bool> WaitForAutoLoadAsync(TimeSpan timeout, CancellationToken ct = default)
    {
        Task finished = _autoLoadFinished.Task;
        if (finished.IsCompleted) return true;
        Task winner = await Task.WhenAny(finished, Task.Delay(timeout, ct));
        return winner == finished;
    }

    [GeneratedRegex(@"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\z")]
    private static partial Regex NameRule();

    /// <summary>True for a cache name: 1 to 64 characters, a letter or digit first, then letters, digits, '.', '_' or '-'.</summary>
    public static bool IsValidName(string? name) => name is not null && NameRule().IsMatch(name);

    /// <summary>
    /// The folder the caches live in: <see cref="OpenTailStingrayServerOptions.CacheDirectory"/> when set, otherwise
    /// <c>_caches</c> beside the model. Null when neither is configured.
    /// </summary>
    public string? DirectoryPath => ResolveDirectory(_options.Value);

    /// <summary>The same resolution as <see cref="DirectoryPath"/>, for a given option set.</summary>
    public static string? ResolveDirectory(OpenTailStingrayServerOptions options)
    {
        if (!string.IsNullOrWhiteSpace(options.CacheDirectory)) return Path.GetFullPath(options.CacheDirectory);
        if (string.IsNullOrWhiteSpace(options.ModelPath)) return null;
        string? modelFolder = Path.GetDirectoryName(Path.GetFullPath(options.ModelPath));
        return modelFolder is null ? null : Path.Combine(modelFolder, "_caches");
    }

    /// <summary>
    /// The bytes of every saved cache file in the folder these options resolve to; 0 when there is no folder or it does not exist.
    /// The automatic prefix budget reserves this much so the saved caches can load after a restart (plan 7.5).
    /// </summary>
    public static long OnDiskBytes(OpenTailStingrayServerOptions options)
    {
        string? dir = ResolveDirectory(options);
        if (dir is null || !Directory.Exists(dir)) return 0;
        long total = 0;
        foreach (string file in EnumerateCacheFiles(dir))
            total += new FileInfo(file).Length;
        return total;
    }

    /// <summary>The disk budget for all saved caches together, in bytes (<see cref="OpenTailStingrayServerOptions.CacheMaxGb"/>).</summary>
    public long BudgetBytes
    {
        get
        {
            double bytes = _options.Value.CacheMaxGb * BytesPerGb;
            if (!double.IsFinite(bytes) || bytes <= 0) return 0;
            return bytes >= long.MaxValue ? long.MaxValue : (long)bytes;
        }
    }

    /// <summary>
    /// The identity of this process's model, template and tokenizer. Computed on first use and kept, so call it only after
    /// the engine is loaded: the template and tokenizer exist only then.
    /// </summary>
    public SavedCacheIdentity GetIdentity(ChatTemplateRenderer renderer, ITokenizer? tokenizer)
    {
        lock (_stateLock)
            return _identity ??= SavedCacheIdentity.Compute(_options.Value.ModelPath, renderer, tokenizer);
    }

    /// <summary>True when the directory holds at least one cache file.</summary>
    public bool HasFiles() => DirectoryPath is { } dir && Directory.Exists(dir) && EnumerateCacheFiles(dir).Any();

    /// <summary>True when a cache file with this name exists.</summary>
    public bool Exists(string name) => DirectoryPath is { } dir && File.Exists(PathFor(dir, name));

    /// <summary>Lists every cache file with its header, loadability and reason. Reads headers only, not state.</summary>
    public async Task<IReadOnlyList<SavedCacheEntry>> ListAsync(SavedCacheIdentity identity, CancellationToken ct = default)
    {
        if (DirectoryPath is not { } dir || !Directory.Exists(dir)) return [];
        var entries = new List<SavedCacheEntry>();
        foreach (string file in EnumerateCacheFiles(dir))
        {
            ct.ThrowIfCancellationRequested();
            string name = Path.GetFileNameWithoutExtension(file);
            try
            {
                long bytes = new FileInfo(file).Length;
                SavedCacheHeader? header = null;
                string? reason;
                try
                {
                    // Under the file gate, one file at a time: Windows refuses to replace a file that is open here, so a
                    // save to the same name would fail.
                    await _fileGate.WaitAsync(ct);
                    try { header = (await SavedCacheFile.ReadAsync(file, includeState: false, ct)).Header; }
                    finally { _fileGate.Release(); }
                    reason = identity.Mismatch(header);
                }
                catch (SavedCacheException ex)
                {
                    reason = ex.Message;
                }
                entries.Add(new SavedCacheEntry(name, bytes, header, IsLoaded(name), reason is null, reason));
            }
            catch (IOException)
            {
                // Removed between enumeration and read: it is no longer a cache.
            }
        }
        return entries;
    }

    /// <summary>
    /// Reads a cache under the file gate. Returns null when no file has this name. Throws <see cref="SavedCacheException"/>
    /// when the file is damaged.
    /// </summary>
    public async Task<SavedCacheContents?> ReadAsync(string name, bool includeState, CancellationToken ct = default)
    {
        string path = PathFor(RequireDirectory(), name);
        await _fileGate.WaitAsync(ct);
        try
        {
            if (!File.Exists(path)) return null;
            return await SavedCacheFile.ReadAsync(path, includeState, ct);
        }
        finally
        {
            _fileGate.Release();
        }
    }

    /// <summary>
    /// Writes a cache under the file gate and returns the file's size in bytes. Refuses, before writing anything, when the
    /// caches would exceed the budget (<see cref="SavedCacheBudgetException"/>). The file being replaced does not count, and
    /// no other cache is removed to make room.
    /// </summary>
    public async Task<long> SaveAsync(string name, SavedCacheIdentity identity, int[] tokens, SavedStateBody state, CancellationToken ct = default)
    {
        string dir = RequireDirectory();
        string path = PathFor(dir, name);
        await _fileGate.WaitAsync(ct);
        try
        {
            Directory.CreateDirectory(dir);
            long others = 0;
            foreach (string file in EnumerateCacheFiles(dir))
                if (!string.Equals(file, path, StringComparison.OrdinalIgnoreCase))
                    others += new FileInfo(file).Length;
            long incoming = state.Length + 4L * tokens.Length + HeaderAllowanceBytes;
            long budget = BudgetBytes;
            if (others + incoming > budget)
                throw new SavedCacheBudgetException(
                    $"The saved caches would take {(others + incoming) / 1048576.0:F1} MiB, over STINGRAY_CACHE_MAX_GB " +
                    $"({budget / 1048576.0:F1} MiB). No cache was removed to make room: delete one with " +
                    "DELETE /v1/caches/{name}, or raise the limit.");

            var header = new SavedCacheHeader(name, DateTime.UtcNow, identity.ModelFileName, identity.ModelFileSize,
                identity.ModelHeaderSha256, identity.TemplateSha256, identity.TokenizerSha256, tokens.Length, state.Length, "");
            await SavedCacheFile.WriteAsync(path, header, tokens, state, ct);
            return new FileInfo(path).Length;
        }
        finally
        {
            _fileGate.Release();
        }
    }

    /// <summary>Deletes a cache file under the file gate and forgets it as loaded. False when no file has this name.</summary>
    public async Task<bool> DeleteAsync(string name, CancellationToken ct = default)
    {
        string path = PathFor(RequireDirectory(), name);
        await _fileGate.WaitAsync(ct);
        try
        {
            if (!File.Exists(path)) return false;
            File.Delete(path);
            lock (_stateLock) _loaded.Remove(name);
            return true;
        }
        finally
        {
            _fileGate.Release();
        }
    }

    /// <summary>True when this process has pinned the cache's state in the engine.</summary>
    public bool IsLoaded(string name)
    {
        lock (_stateLock) return _loaded.Contains(name);
    }

    /// <summary>Records that the cache's state is pinned in the engine.</summary>
    public void MarkLoaded(string name)
    {
        lock (_stateLock) _loaded.Add(name);
    }

    /// <summary>Records that the cache's state is not pinned in the engine.</summary>
    public void MarkUnloaded(string name)
    {
        lock (_stateLock) _loaded.Remove(name);
    }

    private string RequireDirectory() =>
        DirectoryPath ?? throw new InvalidOperationException("No cache directory: set STINGRAY_CACHE_DIR or STINGRAY_MODEL.");

    private static string PathFor(string directory, string name)
    {
        // The name becomes a file name: refuse anything the endpoints would not have accepted, whatever the caller.
        if (!IsValidName(name)) throw new ArgumentException("Not a valid cache name.", nameof(name));
        return Path.Combine(directory, name + SavedCacheFile.Extension);
    }

    private static IEnumerable<string> EnumerateCacheFiles(string directory) =>
        Directory.EnumerateFiles(directory, "*" + SavedCacheFile.Extension)
            .Where(f => string.Equals(Path.GetExtension(f), SavedCacheFile.Extension, StringComparison.OrdinalIgnoreCase));
}
