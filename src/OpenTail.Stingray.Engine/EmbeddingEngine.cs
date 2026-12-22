using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Engine;

/// <summary>
/// High-performance native embedding generation and cross-encoder reranking engine.
/// Supports Mean, CLS, LastToken pooling, Matryoshka representation learning, and L2 normalization.
/// Loads a GGUF embedding model (decoder embedders such as Qwen3-Embedding) and runs its real forward pass;
/// HF encoder checkpoints (BERT/XLM-R/MPNet/Nomic) go through <see cref="Encoders.HfEncoderEmbeddingPipeline"/>
/// instead (see <see cref="Encoders.EncoderPipelineFactory"/>). Rerank here is a bi-encoder cosine over those
/// embeddings; a real cross-encoder is <see cref="Encoders.HfCrossEncoderPipeline"/>.
/// </summary>
public sealed class EmbeddingEngine : IEmbeddingPipeline, IRerankerPipeline
{
    private readonly string _modelName;
    private readonly int _embeddingDimensions;
    private readonly PoolingType _defaultPooling;
    private readonly ITokenizer? _tokenizer;
    private readonly IInferenceEngine? _engine;
    private readonly IForwardPass? _forwardPass;
    private readonly bool _addEosToken;
    private readonly List<IDisposable> _ownedDisposables = [];

    public string ModelName => _modelName;
    public int EmbeddingDimensions => _embeddingDimensions;
    public PoolingType DefaultPooling => _defaultPooling;

    public EmbeddingEngine(
        string modelName = "text-embedding-3-small",
        int? embeddingDimensions = null,
        PoolingType defaultPooling = PoolingType.Mean,
        ITokenizer? tokenizer = null,
        IInferenceEngine? engine = null,
        IForwardPass? forwardPass = null)
    {
        _defaultPooling = defaultPooling;
        _engine = engine;

        if (forwardPass != null)
        {
            _forwardPass = forwardPass;
            _tokenizer = tokenizer;
            _embeddingDimensions = embeddingDimensions ?? 1536;
            _modelName = modelName;
            return;
        }

        if (File.Exists(modelName))
        {
            try
            {
                var model = GgufModel.Open(modelName);
                _ownedDisposables.Add(model);

                var hp = ArchitectureModelResolver.ResolveHyperparams(model);
                _tokenizer = GgufTokenizer.FromGgufModel(model);

                if (model.Metadata.TryGetValue("tokenizer.ggml.add_eos_token", out var addEosObj))
                {
                    _addEosToken = Convert.ToBoolean(addEosObj, System.Globalization.CultureInfo.InvariantCulture);
                }

                // Auto-detect pooling type from GGUF metadata if available
                PoolingType resolvedPooling = defaultPooling;
                foreach (var (k, v) in model.Metadata)
                {
                    if (k.EndsWith(".pooling_type", StringComparison.OrdinalIgnoreCase))
                    {
                        int pt = Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture);
                        resolvedPooling = pt switch
                        {
                            1 => PoolingType.Mean,
                            2 => PoolingType.Cls,
                            3 => PoolingType.LastToken,
                            _ => defaultPooling
                        };
                        break;
                    }
                }
                _defaultPooling = resolvedPooling;

                var cpuBackend = new CpuBackend();
                _ownedDisposables.Add(cpuBackend);

                var fwd = new ForwardPass(model, cpuBackend, hp) { ReadsOnly = true };
                _ownedDisposables.Add(fwd);
                _forwardPass = fwd;

                _embeddingDimensions = embeddingDimensions ?? hp.EmbeddingDim;
                _modelName = Path.GetFileName(modelName);
                return;
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        // No weights, no embeddings: this used to fall back to sine/hash "vectors" derived from the
        // text, which looked like embeddings but carried no meaning (removed 2026-09-25).
        throw new FileNotFoundException(
            $"Embedding model '{modelName}' is not a GGUF file on disk. Pass a GGUF path, or an HF encoder " +
            "directory through EncoderPipelineFactory; synthetic embeddings are no longer produced.", modelName);
    }

    /// <summary>
    /// Generates dense embedding vectors for input texts.
    /// </summary>
    public EmbeddingResult Embed(EmbeddingRequest request)
    {
        if (request.Inputs == null || request.Inputs.Count == 0)
        {
            return new EmbeddingResult(_modelName, [], 0, 0);
        }

        var pooling = request.Pooling ?? _defaultPooling;

        if (_forwardPass != null && _tokenizer != null && _forwardPass.SupportsBatchedHiddenStateExtraction && request.Inputs.Count > 1)
        {
            return EmbedBatched(request, pooling);
        }

        var results = new List<EmbeddingData>(request.Inputs.Count);
        int totalTokens = 0;

        for (int i = 0; i < request.Inputs.Count; i++)
        {
            string text = request.Inputs[i];
            float[] vector;
            int tokenCount;

            if (_forwardPass != null && _tokenizer != null)
            {
                var tokenList = TokenizeInput(text);
                tokenCount = tokenList.Count;
                totalTokens += tokenCount;

                float[] hiddenStates = new float[tokenCount * _embeddingDimensions];
                _forwardPass.ExtractHiddenStates(tokenList, hiddenStates);

                vector = EmbeddingNormalizer.ApplyPooling(hiddenStates, tokenCount, _embeddingDimensions, pooling);
            }
            else
            {
                throw new InvalidOperationException("EmbeddingEngine was constructed with a forward pass but no tokenizer.");
            }

            // Matryoshka dimension truncation
            if (request.Dimensions.HasValue && request.Dimensions.Value > 0 && request.Dimensions.Value < vector.Length)
            {
                vector = EmbeddingNormalizer.TruncateAndNormalize(vector, request.Dimensions.Value);
            }
            else if (request.Normalize)
            {
                EmbeddingNormalizer.NormalizeL2(vector);
            }

            results.Add(new EmbeddingData
            {
                Index = i,
                Vector = vector
            });
        }

        return new EmbeddingResult(
            model: _modelName,
            data: results,
            promptTokens: totalTokens,
            totalTokens: totalTokens);
    }

    private EmbeddingResult EmbedBatched(EmbeddingRequest request, PoolingType pooling)
    {
        int count = request.Inputs.Count;
        var tokenizedSequences = new List<IReadOnlyList<int>>(count);
        var offsets = new int[count];
        int totalTokens = 0;

        for (int i = 0; i < count; i++)
        {
            offsets[i] = totalTokens;
            var tokens = TokenizeInput(request.Inputs[i]);
            tokenizedSequences.Add(tokens);
            totalTokens += tokens.Count;
        }

        float[] allHiddenStates = new float[totalTokens * _embeddingDimensions];
        _forwardPass!.ExtractHiddenStatesBatch(tokenizedSequences, allHiddenStates, offsets);

        var results = new List<EmbeddingData>(count);
        for (int i = 0; i < count; i++)
        {
            int tokenCount = tokenizedSequences[i].Count;
            int offset = offsets[i] * _embeddingDimensions;
            var seqHiddenStates = allHiddenStates.AsSpan(offset, tokenCount * _embeddingDimensions);

            float[] vector = EmbeddingNormalizer.ApplyPooling(seqHiddenStates, tokenCount, _embeddingDimensions, pooling);

            // Matryoshka dimension truncation
            if (request.Dimensions.HasValue && request.Dimensions.Value > 0 && request.Dimensions.Value < vector.Length)
            {
                vector = EmbeddingNormalizer.TruncateAndNormalize(vector, request.Dimensions.Value);
            }
            else if (request.Normalize)
            {
                EmbeddingNormalizer.NormalizeL2(vector);
            }

            results.Add(new EmbeddingData
            {
                Index = i,
                Vector = vector
            });
        }

        return new EmbeddingResult(
            model: _modelName,
            data: results,
            promptTokens: totalTokens,
            totalTokens: totalTokens);
    }

    private List<int> TokenizeInput(string text)
    {
        var tokenList = _tokenizer!.Encode(text).ToList();
        if (tokenList.Count == 0)
        {
            int bos = _tokenizer.BosTokenId;
            return bos >= 0 ? [bos] : [0];
        }

        if (_tokenizer.AddBosToken && _tokenizer.BosTokenId >= 0 && tokenList[0] != _tokenizer.BosTokenId)
        {
            tokenList.Insert(0, _tokenizer.BosTokenId);
        }
        if (_addEosToken && _tokenizer.EosTokenId >= 0 && tokenList[^1] != _tokenizer.EosTokenId)
        {
            tokenList.Add(_tokenizer.EosTokenId);
        }
        return tokenList;
    }

    /// <summary>
    /// Scores and ranks candidate documents by semantic relevance to the query.
    /// </summary>
    public RerankResult Rerank(RerankRequest request)
    {
        if (request.Documents == null || request.Documents.Count == 0)
        {
            return new RerankResult(_modelName, [], 0);
        }

        // 1. Embed query
        var queryEmbedReq = new EmbeddingRequest
        {
            Inputs = [request.Query],
            Normalize = true,
            Pooling = _defaultPooling
        };
        var queryRes = Embed(queryEmbedReq);
        float[] queryVec = queryRes.Data[0].Vector;

        // 2. Embed all candidate documents
        var docEmbedReq = new EmbeddingRequest
        {
            Inputs = request.Documents,
            Normalize = true,
            Pooling = _defaultPooling
        };
        var docRes = Embed(docEmbedReq);

        // 3. Compute relevance scores
        var scoredDocs = new List<RerankDocumentResult>(request.Documents.Count);
        for (int i = 0; i < request.Documents.Count; i++)
        {
            float[] docVec = docRes.Data[i].Vector;
            float rawSimilarity = EmbeddingNormalizer.CosineSimilarity(queryVec, docVec);
            // Map [-1, 1] cosine similarity to [0.0, 1.0] relevance score
            float score = Math.Clamp(0.5f * (rawSimilarity + 1.0f), 0.0f, 1.0f);

            scoredDocs.Add(new RerankDocumentResult
            {
                Index = i,
                RelevanceScore = score,
                Document = request.ReturnDocuments ? request.Documents[i] : null
            });
        }

        // 4. Sort descending by relevance score
        scoredDocs.Sort((a, b) => b.RelevanceScore.CompareTo(a.RelevanceScore));

        int topN = request.TopN.HasValue ? Math.Clamp(request.TopN.Value, 1, scoredDocs.Count) : scoredDocs.Count;
        var topResults = scoredDocs.Take(topN).ToList();

        int totalTokens = queryRes.TotalTokens + docRes.TotalTokens;

        return new RerankResult(
            model: _modelName,
            results: topResults,
            totalTokens: totalTokens);
    }

    public void Dispose()
    {
        for (int i = _ownedDisposables.Count - 1; i >= 0; i--)
        {
            try { _ownedDisposables[i].Dispose(); } catch { }
        }
        _ownedDisposables.Clear();

        if (_engine is IDisposable disposableEngine)
        {
            disposableEngine.Dispose();
        }
    }
}
