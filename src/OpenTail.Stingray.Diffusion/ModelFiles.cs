namespace OpenTail.Stingray.Diffusion;

/// <summary>Finds the files a picture model needs besides its own, for the command line and the server alike.</summary>
public static class ModelFiles
{
    /// <summary>The Qwen3-VL that reads a model's prompt: first the file the guides name, then any other of that size.</summary>
    internal static readonly string[] Reader4B = ["Qwen3-VL-4B-Instruct-Q4_K_M.gguf", "Qwen3-VL-4B-Instruct*.gguf", "Qwen3VL-4B-Instruct*.gguf"];

    /// <inheritdoc cref="Reader4B"/>
    internal static readonly string[] Reader8B = ["Qwen3VL-8B-Instruct-Q8_0.gguf", "Qwen3VL-8B-Instruct*.gguf", "Qwen3-VL-8B-Instruct*.gguf"];

    /// <summary>
    /// The first of <paramref name="names"/> that is there (a name may hold a <c>*</c>): in the model's folder, else in the folder above, else in the other folders beside
    /// the model's own, by name, as a prompt reader often sits in another model's folder. Null when there is none.
    /// </summary>
    public static string? Beside(string modelPath, params ReadOnlySpan<string> names)
    {
        string? folder = Path.GetDirectoryName(Path.GetFullPath(modelPath)), above = Path.GetDirectoryName(folder);
        List<string> folders = [.. new[] { folder, above }.OfType<string>().Where(Directory.Exists)];
        if (above is not null && Directory.Exists(above))
            folders.AddRange(Directory.GetDirectories(above).Order(StringComparer.OrdinalIgnoreCase));
        foreach (string name in names)
            foreach (string directory in folders)
                if (FirstIn(directory, name) is { } found)
                    return found;
        return null;
    }

    /// <summary>The prompt reader and the picture decoder of a model, each under the name to ask for when it is missing (its path is null then).</summary>
    internal static (string Needed, string? Path)[] ReaderAndDecoder(string modelPath, string[] reader, string decoder) =>
        [(reader[0], Beside(modelPath, reader)), (decoder, Beside(modelPath, decoder))];

    /// <summary>The first <paramref name="name"/> (it may hold a <c>*</c>) in a folder that lies beside the model file, or null.</summary>
    internal static string? InFolder(string modelPath, string folder, string name) => FirstIn(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath))!, folder), name);

    /// <summary>The eye of a prompt reader: the mmproj file in its folder, or null.</summary>
    public static string? EyeOf(string readerPath) => FirstIn(Path.GetDirectoryName(Path.GetFullPath(readerPath))!, "mmproj*.gguf");

    private static string? FirstIn(string directory, string name)
    {
        if (!name.Contains('*')) return File.Exists(Path.Combine(directory, name)) ? Path.Combine(directory, name) : null;
        bool eye = name.StartsWith("mmproj", StringComparison.Ordinal);   // else it is no reader, though some are named after theirs
        try { return Directory.EnumerateFiles(directory, name).Where(f => eye || !Path.GetFileName(f).Contains("mmproj")).Order(StringComparer.Ordinal).FirstOrDefault(); }
        catch (Exception ex) when (ex is UnauthorizedAccessException or IOException) { return null; }   // a folder beside the model's that is not ours to read
    }
}
