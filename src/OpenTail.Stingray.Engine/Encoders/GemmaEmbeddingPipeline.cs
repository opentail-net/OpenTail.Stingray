using System.Numerics.Tensors;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;

namespace OpenTail.Stingray.Engine.Encoders;

/// <summary>
/// Embedding pipeline for the <c>gemma-embedding</c> (EmbeddingGemma) GGUF: SentencePiece ids from <see cref="GgufTokenizer"/> (BOS and EOS
/// from the GGUF keys, as llama-server), <see cref="GemmaEmbeddingEncoder"/> (mean pooling and the dense head), Euclidean normalisation.
/// </summary>
public sealed class GemmaEmbeddingPipeline : IEmbeddingPipeline
{
    private readonly GgufModel _model;
    private readonly IDisposable _encoder;
    private readonly Func<IReadOnlyList<int>, float[]> _encode;
    private readonly int _dimensions;
    private readonly bool _supportsMatryoshka;
    private readonly GgufTokenizer _tokenizer;
    private readonly int _bos, _eos;
    private readonly bool _addBos, _addEos;

    public string ModelName { get; }
    public int EmbeddingDimensions => _dimensions;
    public PoolingType DefaultPooling => PoolingType.Mean;

    private GemmaEmbeddingPipeline(GgufModel model, IDisposable encoder, Func<IReadOnlyList<int>, float[]> encode, int dimensions,
        GgufTokenizer tokenizer, string name, bool supportsMatryoshka,
        int bos, int eos, bool addBos, bool addEos)
    {
        _model = model; _encoder = encoder; _encode = encode; _dimensions = dimensions; _tokenizer = tokenizer; ModelName = name;
        _supportsMatryoshka = supportsMatryoshka;
        _bos = bos; _eos = eos; _addBos = addBos; _addEos = addEos;
    }

    /// <summary>Loads the pipeline from a <c>gemma-embedding</c> GGUF (the file stays open until <see cref="Dispose"/>).</summary>
    public static GemmaEmbeddingPipeline LoadGguf(string ggufPath)
    {
        var model = GgufModel.Open(ggufPath);
        try
        {
            var tokenizer = GgufTokenizer.FromGgufModel(model);
            IDisposable encoder;
            Func<IReadOnlyList<int>, float[]> encode;
            int dimensions;
            bool isGemma2 = model.Metadata.TryGetValue("general.architecture", out var architecture) && architecture as string == "gemma-embedding2";
            if (isGemma2)
            {
                var gemma2 = GemmaEmbedding2Encoder.Load(model);
                encoder = gemma2; encode = gemma2.Encode; dimensions = gemma2.EmbeddingDimensions;
            }
            else
            {
                var gemma = GemmaEmbeddingEncoder.Load(model);
                encoder = gemma; encode = gemma.Encode; dimensions = gemma.EmbeddingDimensions;
            }
            string name = model.Metadata.TryGetValue("general.name", out var gn) && gn is string s && s.Length > 0
                ? s : Path.GetFileNameWithoutExtension(ggufPath);
            int I(string key, int fallback) => model.Metadata.TryGetValue(key, out var v) ? Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture) : fallback;
            bool B(string key, bool fallback) => model.Metadata.TryGetValue(key, out var v) && v is bool b ? b : fallback;
            return new GemmaEmbeddingPipeline(model, encoder, encode, dimensions, tokenizer, name, isGemma2,
                I("tokenizer.ggml.bos_token_id", 2), I("tokenizer.ggml.eos_token_id", 1),
                B("tokenizer.ggml.add_bos_token", true), B("tokenizer.ggml.add_eos_token", true));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The token ids the pipeline feeds the encoder for <paramref name="text"/>: the SentencePiece ids, with BOS and EOS added as the GGUF
    /// requests (<c>add_bos_token</c>, <c>add_eos_token</c>) unless the tokenizer already placed them.
    /// </summary>
    public int[] Tokenize(string text)
    {
        var core = _tokenizer.Encode(text);
        var ids = new List<int>(core.Count + 2);
        if (_addBos && (core.Count == 0 || core[0] != _bos)) ids.Add(_bos);
        ids.AddRange(core);
        if (_addEos && (ids.Count == 0 || ids[^1] != _eos)) ids.Add(_eos);
        return ids.ToArray();
    }

    public EmbeddingResult Embed(EmbeddingRequest request)
    {
        if (_supportsMatryoshka && request.Pooling is { } pooling && pooling != PoolingType.Mean)
            throw new NotSupportedException("EmbeddingGemma 2 requires mean pooling.");
        if (request.Dimensions is int d && d != EmbeddingDimensions &&
            (!_supportsMatryoshka || d is not (128 or 256 or 512) || d > EmbeddingDimensions))
            throw new NotSupportedException($"{ModelName} produces {EmbeddingDimensions}-dimensional embeddings; Matryoshka truncation to {d} is not supported.");

        var data = new List<EmbeddingData>(request.Inputs.Count);
        int tokens = 0;
        for (int i = 0; i < request.Inputs.Count; i++)
        {
            var ids = Tokenize(request.Inputs[i]);
            tokens += ids.Length;
            var v = _encode(ids);
            if (request.Dimensions is int size && size != v.Length) v = v[..size];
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
