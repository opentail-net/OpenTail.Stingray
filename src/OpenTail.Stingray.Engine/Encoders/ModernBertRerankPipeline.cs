using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// Cross-encoder reranker from a GGUF <c>modern-bert</c> checkpoint (plan <c>docs/2-coverage/2026-11-29-modernbert-port-plan.md</c>).
/// Each (query, document) pair is framed as llama.cpp 36d818e16 does for a reranker without a rerank chat template
/// (<c>format_prompt_rerank</c> fallback): <c>[BOS] query [EOS] doc [EOS]</c>, no SEP. The score is the classifier's raw logit
/// (not a sigmoid), which is what llama-server's <c>/v1/rerank</c> reports as <c>relevance_score</c>.
/// Truncation (our rule, not checked against llama-server): when a pair exceeds <see cref="MaxSequenceLength"/>, the document
/// tokens are cut first, then the query tokens if the query alone does not fit.
/// </summary>
public sealed class ModernBertRerankPipeline : IRerankerPipeline
{
    private const int SpecialTokensPerPair = 3; // [BOS], [EOS] after the query, [EOS] after the document

    private readonly GgufModel _model;
    private readonly GgufTokenizer _tokenizer;
    private readonly ModernBertEncoder _encoder;
    private readonly int _bos, _eos;

    public string ModelName { get; }

    /// <summary>The longest framed pair the model takes (<c>context_length</c>).</summary>
    public int MaxSequenceLength => _encoder.MaxSequenceLength;

    private ModernBertRerankPipeline(string name, GgufModel model, GgufTokenizer tokenizer, ModernBertEncoder encoder, int bos, int eos)
    {
        ModelName = name;
        _model = model;
        _tokenizer = tokenizer;
        _encoder = encoder;
        _bos = bos;
        _eos = eos;
    }

    /// <summary>Loads the reranker from a GGUF file. The caller disposes the result.</summary>
    public static ModernBertRerankPipeline Load(string path)
    {
        var model = GgufModel.Open(path);
        try
        {
            var tokenizer = GgufTokenizer.FromGgufModel(model);
            var encoder = ModernBertEncoder.Load(model);
            return new ModernBertRerankPipeline(Path.GetFileName(path), model, tokenizer, encoder, tokenizer.BosTokenId, tokenizer.EosTokenId);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Frames one pair as <c>[BOS] query [EOS] doc [EOS]</c>, truncating to <paramref name="maxLength"/> (see the class summary).</summary>
    public static int[] Frame(IReadOnlyList<int> query, IReadOnlyList<int> doc, int bos, int eos, int maxLength)
    {
        int budget = maxLength - SpecialTokensPerPair;
        if (budget < 0) throw new ArgumentOutOfRangeException(nameof(maxLength), "The model's context is too small for any pair.");
        int q = Math.Min(query.Count, budget);
        int d = Math.Min(doc.Count, budget - q);
        var ids = new int[q + d + SpecialTokensPerPair];
        int p = 0;
        ids[p++] = bos;
        for (int i = 0; i < q; i++) ids[p++] = query[i];
        ids[p++] = eos;
        for (int i = 0; i < d; i++) ids[p++] = doc[i];
        ids[p] = eos;
        return ids;
    }

    /// <summary>The classifier logit per document, in input order.</summary>
    public float[] Score(string query, IReadOnlyList<string> documents) => ScoreAndCount(query, documents).Scores;

    private (float[] Scores, int Tokens) ScoreAndCount(string query, IReadOnlyList<string> documents)
    {
        var q = _tokenizer.Encode(query);
        var scores = new float[documents.Count];
        int tokens = 0;
        for (int i = 0; i < documents.Count; i++)
        {
            var framed = Frame(q, _tokenizer.Encode(documents[i]), _bos, _eos, MaxSequenceLength);
            tokens += framed.Length;
            scores[i] = _encoder.Score(framed);
        }
        return (scores, tokens);
    }

    public RerankResult Rerank(RerankRequest request)
    {
        var (scores, tokens) = ScoreAndCount(request.Query, request.Documents);
        var ranked = scores.Select((s, i) => new RerankDocumentResult
        {
            Index = i,
            RelevanceScore = s,
            Document = request.ReturnDocuments ? request.Documents[i] : null,
        }).OrderByDescending(r => r.RelevanceScore).ToList();
        if (request.TopN is int n && n >= 0 && n < ranked.Count) ranked = ranked.Take(n).ToList();
        return new RerankResult(ModelName, ranked, tokens);
    }

    public void Dispose()
    {
        _encoder.Dispose();
        _model.Dispose();
    }
}
