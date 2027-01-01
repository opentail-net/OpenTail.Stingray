namespace OpenTail.Stingray.Audio;

/// <summary>Keeps what a pipeline last learned from a reference clip, as long as the file stays the same.</summary>
internal sealed class ReferenceCache<T>
{
    private readonly object _gate = new();
    private (string Path, long Length, DateTime Modified, T Features)? _entry;

    internal T Get(string path, Func<string, T> extract)
    {
        string fullPath = Path.GetFullPath(path);
        lock (_gate)
        {
            var file = new FileInfo(fullPath);
            long length = file.Length;
            DateTime modified = file.LastWriteTimeUtc;
            if (_entry is { } entry && entry.Path == fullPath && entry.Length == length && entry.Modified == modified) return entry.Features;

            T features = extract(fullPath);
            _entry = (fullPath, length, modified, features);
            return features;
        }
    }
}
