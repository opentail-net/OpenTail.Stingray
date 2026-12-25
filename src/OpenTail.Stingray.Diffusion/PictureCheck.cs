using System.Text.RegularExpressions;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.QwenImage21;
using OpenTail.Stingray.Vision;

namespace OpenTail.Stingray.Diffusion;

/// <summary>Something a prompt asks a number of. <paramref name="Found"/> is how many the picture has, or null when the reader did not say.</summary>
public sealed record PictureCount(string Thing, int Asked, int? Found)
{
    public bool Right => Found == Asked;
}

/// <summary>
/// Counts, in a finished picture, the things its prompt asked a number of. Quick picture models draw two bottles for three; a Qwen3-VL, which many of them read their
/// prompts with anyway, sees it. It is not told what was asked when it counts, so that it does not agree out of politeness. It runs on the processor.
/// </summary>
public sealed partial class PictureCheck : IDisposable
{
    private const int MostTokens = 4096;

    private readonly GgufModel _model;
    private readonly ModelHyperparams _hp;
    private readonly GgufTokenizer _tokenizer;
    private readonly Cpu.CpuBackend _backend = new();
    private readonly string _eyePath;

    /// <param name="readerPath">A Qwen3-VL GGUF.</param>
    /// <param name="eyePath">Its mmproj GGUF.</param>
    public PictureCheck(string readerPath, string eyePath)
    {
        _eyePath = eyePath;
        _model = GgufModel.Open(readerPath);
        _hp = ArchitectureModelResolver.ResolveHyperparams(_model);
        _tokenizer = GgufTokenizer.FromGgufModel(_model);
    }

    /// <summary>The Qwen3-VL and its eye for a picture model: the asked ones, else the reader in the model's folders. A path is null when there is none.</summary>
    public static (string? Reader, string? Eye) FindReader(string modelPath, string? askedReader = null, string? askedEye = null)
    {
        string? reader = askedReader is not null && IsQwen3Vl(askedReader) ? askedReader : ModelFiles.Beside(modelPath, [.. ModelFiles.Reader4B, .. ModelFiles.Reader8B]);
        return (reader, askedEye ?? (reader is null ? null : ModelFiles.EyeOf(reader)));
    }

    private static bool IsQwen3Vl(string path) => Path.GetFileName(path).Replace("-", "").Contains("Qwen3VL", StringComparison.OrdinalIgnoreCase);

    /// <summary>What the prompt asks a number of, and how many of each the picture has. Empty when the prompt asks for no more than one of anything.</summary>
    public PictureCount[] Count(string prompt, string picturePath)
    {
        var asked = ReadCounts(Answer(
            $"List the things this picture prompt asks for a certain number of. Reply with one line only, like this: cups=3, plates=1. Prompt: \"{prompt}\"", null));
        if (!NamesNumbers(asked)) return [];

        string form = string.Join(", ", asked.Select(a => $"{a.Thing}=N"));
        var found = ReadCounts(Answer($"Count the objects in this picture. Reply with one line only, in this form: {form}", picturePath));
        return Compare(asked, found);
    }

    /// <summary>Whether a prompt asks for more than one of anything. "A lighthouse in a storm" does not, though the reader lists one lighthouse and one storm.</summary>
    internal static bool NamesNumbers((string Thing, int Count)[] asked) => asked.Any(a => a.Count > 1);

    internal static PictureCount[] Compare((string Thing, int Count)[] asked, (string Thing, int Count)[] found) =>
        [.. asked.Select(a => new PictureCount(a.Thing, a.Count,
            found.Where(f => f.Thing.Equals(a.Thing, StringComparison.OrdinalIgnoreCase)).Select(f => (int?)f.Count).FirstOrDefault()))];

    /// <summary>The "cups=3" pairs of an answer, each thing once.</summary>
    internal static (string Thing, int Count)[] ReadCounts(string answer) =>
        [.. CountPattern().Matches(answer).Where(m => int.TryParse(m.Groups[2].ValueSpan, out _)).Select(m => (Thing: m.Groups[1].Value, Count: int.Parse(m.Groups[2].ValueSpan)))
            .DistinctBy(c => c.Thing, StringComparer.OrdinalIgnoreCase)];

    [GeneratedRegex(@"(\p{L}[\p{L}\p{N} _'-]*?)\s*=\s*(\d+)")]
    private static partial Regex CountPattern();

    /// <summary>The reader's most likely answer to a question, about a picture or not.</summary>
    private string Answer(string question, string? picturePath)
    {
        QwenImage21Sight[] sights = [];
        if (picturePath is not null)
        {
            using var eye = UnifiedVisionPipeline.Open(_eyePath);
            var rows = eye.EmbedImageFile(picturePath, out int count);
            var (width, height) = eye.LastTokenGrid;
            if (width * height != count) throw new InvalidOperationException($"This check needs the eye of a Qwen3-VL, not {eye.ProjectorType} ({_eyePath}).");
            sights = [new(rows, width, height)];
        }

        int[] places = [.. sights.Select(s => s.Tokens)];
        string seen = string.Concat(places.Select(n => $"<|vision_start|>{string.Concat(Enumerable.Repeat(QwenImage21TextConditioning.PicturePlace, n))}<|vision_end|>"));
        int[] tokens = [.. _tokenizer.Encode($"<|im_start|>user\n{seen}{question}<|im_end|>\n<|im_start|>assistant\n")];
        const int mostWords = 60;
        if (tokens.Length + mostWords > MostTokens) throw new InvalidOperationException($"The prompt and the picture are too long to check ({tokens.Length} tokens).");

        using var forward = new Engine.ForwardPass(_model, _backend, _hp, maxContextLength: MostTokens);
        QwenImage21TextConditioning.Read(forward, tokens[..^1], QwenImage21TextConditioning.PictureStarts(_tokenizer, tokens, places), sights);
        var said = new List<int>();
        for (int next = tokens[^1], at = tokens.Length - 1; said.Count < mostWords; at++)
        {
            next = System.Numerics.Tensors.TensorPrimitives.IndexOfMax(forward.Forward(next, at));
            if (_tokenizer.EogTokenIds.Contains(next)) break;
            said.Add(next);
        }
        return _tokenizer.Decode(said);
    }

    public void Dispose()
    {
        _backend.Dispose();
        _model.Dispose();
    }
}
