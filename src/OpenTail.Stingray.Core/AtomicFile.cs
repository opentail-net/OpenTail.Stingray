namespace OpenTail.Stingray.Core;

/// <summary>The last step of writing a file safely: a finished temporary file takes the place of the old one.</summary>
public static class AtomicFile
{
    private const int Attempts = 8;

    /// <summary>
    /// Moves <paramref name="temp"/> over <paramref name="path"/>. Windows refuses this while any program has the old file open,
    /// and a virus scanner or the search indexer opens a new file for a moment, so a refusal is tried again for about a second
    /// before it is reported. The old file stays whole until the move succeeds.
    /// </summary>
    public static void Replace(string temp, string path)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                File.Move(temp, path, overwrite: true);
                return;
            }
            catch (Exception e) when (e is UnauthorizedAccessException or IOException && attempt < Attempts && File.Exists(temp))
            {
                Thread.Sleep(Math.Min(250, 10 << attempt));
            }
        }
    }
}
