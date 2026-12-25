namespace OpenTail.Stingray.Engine;

/// <summary>The name an engine gives its model in API answers, logs and metrics: the file's, so two models of one architecture can be told apart.</summary>
internal static class ModelName
{
    private static readonly string[] Endings = [".gguf", ".safetensors", ".json"];

    /// <summary>What a checkpoint folder calls its files, which says nothing about the model.</summary>
    private static readonly string[] Generic = ["model", "consolidated", "pytorch_model", "diffusion_pytorch_model"];

    /// <param name="modelPath">A model file or a checkpoint folder.</param>
    /// <param name="fallback">Returned when the path has no name.</param>
    public static string Of(string? modelPath, string fallback)
    {
        string path = (modelPath ?? "").TrimEnd('/', '\\'), name = Path.GetFileName(path);
        // Only known endings go: "Qwen2.5-0.5B" is a folder's whole name.
        while (Endings.FirstOrDefault(e => name.EndsWith(e, StringComparison.OrdinalIgnoreCase)) is { } ending) name = name[..^ending.Length];
        if (name != Path.GetFileName(path) && Generic.Any(g => name.Equals(g, StringComparison.OrdinalIgnoreCase) || name.StartsWith(g + "-0", StringComparison.OrdinalIgnoreCase) || name.StartsWith(g + ".", StringComparison.OrdinalIgnoreCase)))
            name = Path.GetFileName(Path.GetDirectoryName(path)) is { Length: > 0 } folder ? folder : name;
        return name.Length > 0 ? name : fallback;
    }
}
