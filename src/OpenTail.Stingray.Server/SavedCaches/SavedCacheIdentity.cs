using System.Buffers.Binary;
using System.Text;

namespace OpenTail.Stingray.Server.SavedCaches;

/// <summary>
/// What a saved cache must match before it is loaded: the model file, the chat template and the tokenizer of the running
/// server. A state restored into a different model or template gives silent garbage, so every load checks this first.
/// </summary>
public sealed record SavedCacheIdentity(
    string ModelFileName,
    long ModelFileSize,
    string ModelHeaderSha256,
    string TemplateSha256,
    string? TokenizerSha256)
{
    /// <summary>How much of the model file is hashed: enough to tell checkpoints apart without reading gigabytes.</summary>
    public const int ModelHeaderBytes = 1 << 20;

    // Fixed text whose token ids identify the tokenizer: a different vocabulary or merge table encodes it differently.
    private const string TokenizerProbe = "The quick brown fox 123 <|im_start|> é";

    /// <summary>
    /// Computes the identity once for a process. A missing model file (fake hosts in tests) gives size -1 and the hash of
    /// empty input. The tokenizer is null when none is loaded; the template is always present.
    /// </summary>
    public static SavedCacheIdentity Compute(string? modelPath, ChatTemplateRenderer renderer, ITokenizer? tokenizer)
    {
        string fileName = string.IsNullOrEmpty(modelPath) ? "" : Path.GetFileName(modelPath);
        long size = -1;
        byte[] head = [];
        if (!string.IsNullOrEmpty(modelPath) && File.Exists(modelPath))
        {
            size = new FileInfo(modelPath).Length;
            head = new byte[(int)Math.Min(ModelHeaderBytes, size)];
            using var fs = File.OpenRead(modelPath);
            fs.ReadExactly(head);
        }
        return new SavedCacheIdentity(
            fileName,
            size,
            SavedCacheFile.Sha256Hex(head),
            TemplateHash(renderer),
            tokenizer is null ? null : TokenizerHash(tokenizer));
    }

    /// <summary>
    /// Null when a cache with this header may be loaded here. Otherwise the fields that differ, for the 409 reason:
    /// "identity mismatch, these differ: chat template".
    /// </summary>
    public string? Mismatch(SavedCacheHeader header)
    {
        var differs = new List<string>(5);
        if (!string.Equals(header.ModelFileName, ModelFileName, StringComparison.Ordinal)) differs.Add("model file name");
        if (header.ModelFileSize != ModelFileSize) differs.Add("model file size");
        if (!string.Equals(header.ModelHeaderSha256, ModelHeaderSha256, StringComparison.OrdinalIgnoreCase)) differs.Add("model file contents");
        if (!string.Equals(header.TemplateSha256, TemplateSha256, StringComparison.OrdinalIgnoreCase)) differs.Add("chat template");
        if (!string.Equals(header.TokenizerSha256, TokenizerSha256, StringComparison.OrdinalIgnoreCase)) differs.Add("tokenizer");
        return differs.Count == 0 ? null : "identity mismatch, these differ: " + string.Join(", ", differs);
    }

    private static string TemplateHash(ChatTemplateRenderer renderer)
    {
        IReadOnlyList<(string role, string content)> probe = [("system", "s"), ("user", "u")];
        string text;
        try
        {
            text = renderer.Format(probe, enableThinking: true, addGenerationPrompt: true);
        }
        catch (ChatTemplateException ex)
        {
            text = "template error: " + ex.Message;
        }
        return SavedCacheFile.Sha256Hex(Encoding.UTF8.GetBytes(text));
    }

    private static string TokenizerHash(ITokenizer tokenizer)
    {
        IReadOnlyList<int> ids = tokenizer.Encode(TokenizerProbe);
        byte[] bytes = new byte[ids.Count * 4];
        for (int i = 0; i < ids.Count; i++)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * 4), ids[i]);
        return SavedCacheFile.Sha256Hex(bytes);
    }
}
