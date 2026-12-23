using System.Globalization;
using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// Reranker from a text model that answers "yes" or "no" (Qwen3-Reranker): the GGUF carries a prompt with <c>{query}</c> and <c>{document}</c>
/// (<c>tokenizer.chat_template.rerank</c>) and a two-row head (<c>cls.output.weight</c>, rows named by <c>classifier.output_labels</c>), as
/// llama.cpp's converter writes them. The score is the softmax share of "yes" at the last token, 0 to 1. The prompt up to the document is the same
/// for every document of a request, so it is read once and its state is kept.
/// </summary>
public sealed class QwenRerankPipeline : IRerankerPipeline
{
    private const string TemplateKey = "tokenizer.chat_template.rerank";
    private const string QueryMark = "{query}", DocumentMark = "{document}";
    private const int RankPooling = 4;

    /// <summary>The longest prompt read, question and document together.</summary>
    private const int LongestPrompt = 8192;

    private readonly GgufModel _model;
    private readonly CpuBackend _backend;
    private readonly ForwardPass _forward;
    private readonly GgufTokenizer _tokenizer;
    private readonly string _template;
    private readonly float[] _head;
    private readonly int _yes;

    public string ModelName { get; }

    /// <summary>A longer prompt is shortened by cutting the end of the document.</summary>
    public int MaxSequenceLength { get; }

    private QwenRerankPipeline(string path, GgufModel model)
    {
        string file = Path.GetFileName(path);
        if (model.FindTensor("cls.output.weight") is null || !model.Metadata.TryGetValue(TemplateKey, out var t) || t is not string template)
            throw new InvalidDataException($"'{file}' is a reranker without its scoring head or prompt, so its scores would mean nothing. Older conversions " +
                                           "lack them; take a newer one, such as ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF.");
        var hp = ArchitectureModelResolver.ResolveHyperparams(model);
        _head = TransformerEncoder.ReadGgufF32(model, "cls.output.weight");
        string architecture = model.Metadata["general.architecture"] as string ?? "";
        string[] labels = model.Metadata.TryGetValue(architecture + ".classifier.output_labels", out var l) && l is object[] names
            ? [.. names.Select(n => n as string ?? "")] : ["yes", "no"];
        _yes = Array.IndexOf(labels, "yes");
        if (labels.Length != 2 || _yes < 0 || _head.Length != 2 * hp.EmbeddingDim)
            throw new InvalidDataException($"'{file}': the scoring head must have one row for \"yes\" and one for \"no\".");
        SplitTemplate(template, "", out _, out _); // refuse a prompt without both marks now, not at the first request

        ModelName = Path.GetFileNameWithoutExtension(path);
        MaxSequenceLength = Math.Min(LongestPrompt, hp.ContextLength > 0 ? hp.ContextLength : LongestPrompt);
        _template = template;
        _model = model;
        _tokenizer = GgufTokenizer.FromGgufModel(model);
        _backend = new CpuBackend();
        _forward = new ForwardPass(model, _backend, hp, MaxSequenceLength) { ReadsOnly = true };
    }

    /// <summary>True for a decoder GGUF made to rank: by its pooling type, its head, or its name. One that lacks the head is still a reranker,
    /// and <see cref="Load"/> refuses it, rather than letting it pass for an embedding model.</summary>
    public static bool IsRanker(GgufModel model) =>
        model.FindTensor("cls.output.weight") is not null
        || (model.Metadata.TryGetValue("general.architecture", out var a) && model.Metadata.TryGetValue(a + ".pooling_type", out var p)
            && Convert.ToInt32(p, CultureInfo.InvariantCulture) == RankPooling)
        || (model.Metadata.TryGetValue("general.name", out var n) && n is string name && name.Contains("rerank", StringComparison.OrdinalIgnoreCase));

    /// <summary>Loads the reranker. The caller disposes the result.</summary>
    public static QwenRerankPipeline Load(string path)
    {
        var model = GgufModel.Open(path);
        try { return new QwenRerankPipeline(path, model); }
        catch { model.Dispose(); throw; }
    }

    /// <summary>The prompt before and after the document. The space in front of the document belongs to it: the tokenizer joins it to the first word.</summary>
    internal static void SplitTemplate(string template, string query, out string before, out string after)
    {
        int document = template.IndexOf(DocumentMark, StringComparison.Ordinal);
        if (document < 0 || template.IndexOf(QueryMark, StringComparison.Ordinal) is var q && (q < 0 || q > document))
            throw new InvalidDataException("The reranker's prompt must hold {query} and then {document}.");
        before = template[..document].Replace(QueryMark, Plain(query), StringComparison.Ordinal);
        after = template[(document + DocumentMark.Length)..];
    }

    /// <summary>Breaks up chat markers such as <c>&lt;|im_end|&gt;</c> in text from outside: with them a document could close the prompt and answer "yes" itself.</summary>
    internal static string Plain(string text) => text.Replace("<|", "< |", StringComparison.Ordinal);

    /// <summary>How many tokens of one document fit beside the two parts of the prompt. A query that leaves none is refused.</summary>
    internal static int DocumentRoom(int maxLength, int headLength, int tailLength)
    {
        int room = maxLength - headLength - tailLength;
        return room >= 1 ? room : throw new ArgumentException($"The query is too long for this reranker, which reads {maxLength} tokens at a time.");
    }

    /// <summary>What is read after the prompt's head: the document, cut at its end to <paramref name="room"/> tokens, then the whole ending.
    /// The ending is never cut: the model answers from its last tokens.</summary>
    internal static int[] AfterHead(IEnumerable<int> document, int[] tail, int room) => [.. document.Take(room), .. tail];

    /// <summary>The share of "yes" from the two head outputs.</summary>
    internal static float YesShare(float yes, float no) => 1f / (1f + MathF.Exp(no - yes));

    public RerankResult Rerank(RerankRequest request)
    {
        if (request.Documents.Count == 0) return new RerankResult(ModelName, [], 0);

        SplitTemplate(_template, request.Query, out string before, out string after);
        string gap = before.EndsWith(' ') ? " " : "";
        int[] head = [.. _tokenizer.Encode(before[..^gap.Length])];
        int[] tail = [.. _tokenizer.Encode(after)];
        int room = DocumentRoom(MaxSequenceLength, head.Length, tail.Length);

        var ranked = new List<RerankDocumentResult>(request.Documents.Count);
        int tokens = 0;
        try
        {
            _forward.ResetCache();
            _ = _forward.Prefill(head);
            for (int i = 0; i < request.Documents.Count; i++)
            {
                int[] rest = AfterHead(_tokenizer.Encode(gap + Plain(request.Documents[i])), tail, room);
                _forward.TruncateTo(head.Length);
                _ = _forward.Prefill(rest, head.Length);
                var hidden = _forward.LastHidden;
                int n = hidden.Length;
                float yes = TensorPrimitives.Dot(_head.AsSpan(_yes * n, n), hidden), no = TensorPrimitives.Dot(_head.AsSpan((1 - _yes) * n, n), hidden);
                ranked.Add(new RerankDocumentResult
                {
                    Index = i, RelevanceScore = YesShare(yes, no), Document = request.ReturnDocuments ? request.Documents[i] : null,
                });
                tokens += head.Length + rest.Length;
            }
        }
        finally
        {
            _forward.ResetCache();
        }
        IEnumerable<RerankDocumentResult> best = ranked.OrderByDescending(r => r.RelevanceScore);
        if (request.TopN is int top && top >= 0) best = best.Take(top);
        return new RerankResult(ModelName, [.. best], tokens);
    }

    public void Dispose()
    {
        _forward.Dispose();
        _backend.Dispose();
        _model.Dispose();
    }
}
