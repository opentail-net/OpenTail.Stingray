namespace OpenTail.Stingray.Audio.CosyVoice;

/// <summary>Keeps the most recent reference features for a pipeline instance.</summary>
internal sealed class CosyVoice2ReferenceCache
{
    private readonly object _gate = new();
    private (string Path, long Length, DateTime Modified, float[] Speaker, float[] Mel, int[] Tokens)? _entry;

    internal (float[] Speaker, float[] Mel, int[] Tokens) Get(
        string path, Func<string, (float[] Speaker, float[] Mel, int[] Tokens)> extract)
    {
        string fullPath = Path.GetFullPath(path);
        lock (_gate)
        {
            var file = new FileInfo(fullPath);
            long length = file.Length;
            DateTime modified = file.LastWriteTimeUtc;
            if (_entry is { } entry && entry.Path == fullPath && entry.Length == length && entry.Modified == modified)
                return (entry.Speaker, entry.Mel, entry.Tokens);

            var features = extract(fullPath);
            _entry = (fullPath, length, modified, features.Speaker, features.Mel, features.Tokens);
            return features;
        }
    }
}
