using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// Embedding pipeline for a GGUF <c>modern-bert</c> checkpoint (plan <c>docs/2-coverage/2026-11-29-modernbert-port-plan.md</c>, "Embedding
/// route"), checked against llama-server 36d818e16 <c>/v1/embeddings</c> with <c>--pooling mean</c>:
/// E1 framing <c>[BOS] tokens [EOS]</c> (the GGUF's add-BOS and add-EOS flags); E2 mean of the final-normed states over every token, with
/// no classifier head (the head runs only under rank pooling); E3 Euclidean normalisation by default. E5: a dimension other than the
/// hidden size, or a pooling other than mean, is refused.
/// </summary>
public sealed class ModernBertEmbeddingPipeline : IEmbeddingPipeline
{
    private readonly GgufModel _model;
    private readonly GgufTokenizer _tokenizer;
    private readonly ModernBertEncoder _encoder;
    private readonly int _bos, _eos;

    public string ModelName { get; }
    public int EmbeddingDimensions => _encoder.HiddenSize;
    public PoolingType DefaultPooling => PoolingType.Mean;

    private ModernBertEmbeddingPipeline(string name, GgufModel model, GgufTokenizer tokenizer, ModernBertEncoder encoder, int bos, int eos)
    {
        ModelName = name;
        _model = model;
        _tokenizer = tokenizer;
        _encoder = encoder;
        _bos = bos;
        _eos = eos;
    }

    /// <summary>Loads the pipeline from a GGUF file. The caller disposes the result.</summary>
    public static ModernBertEmbeddingPipeline Load(string path)
    {
        var model = GgufModel.Open(path);
        try
        {
            var tokenizer = GgufTokenizer.FromGgufModel(model);
            var encoder = ModernBertEncoder.Load(model);
            return new ModernBertEmbeddingPipeline(Path.GetFileName(path), model, tokenizer, encoder, tokenizer.BosTokenId, tokenizer.EosTokenId);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Frames one text as <c>[BOS] tokens [EOS]</c>, cutting the text tokens so the result fits the model's context.</summary>
    public static int[] Frame(IReadOnlyList<int> core, int bos, int eos, int maxLength)
    {
        int n = Math.Min(core.Count, maxLength - 2);
        var ids = new int[n + 2];
        ids[0] = bos;
        for (int i = 0; i < n; i++) ids[i + 1] = core[i];
        ids[n + 1] = eos;
        return ids;
    }

    public EmbeddingResult Embed(EmbeddingRequest request)
    {
        if (request.Dimensions is int d && d != EmbeddingDimensions)
            throw new NotSupportedException($"{ModelName} produces {EmbeddingDimensions}-dimensional embeddings; Matryoshka truncation to {d} is not supported.");
        if (request.Pooling is PoolingType p && p != PoolingType.Mean)
            throw new NotSupportedException($"{ModelName} supports mean pooling only; {p} is not supported.");

        var data = new List<EmbeddingData>(request.Inputs.Count);
        int tokens = 0;
        for (int i = 0; i < request.Inputs.Count; i++)
        {
            var ids = Frame(_tokenizer.Encode(request.Inputs[i]), _bos, _eos, _encoder.MaxSequenceLength);
            tokens += ids.Length;
            var v = _encoder.Pool(ids);
            if (request.Normalize) TensorPrimitives.Divide(v, MathF.Sqrt(TensorPrimitives.SumOfSquares(v)), v);
            data.Add(new EmbeddingData { Index = i, Vector = v });
        }
        return new EmbeddingResult(ModelName, data, tokens, tokens);
    }

    public void Dispose()
    {
        _encoder.Dispose();
        _model.Dispose();
    }
}
