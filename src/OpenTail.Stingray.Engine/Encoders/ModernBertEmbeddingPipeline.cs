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
    private readonly ModernBertCheckpoint _checkpoint;

    public string ModelName => _checkpoint.Name;
    public int EmbeddingDimensions => _checkpoint.Encoder.HiddenSize;
    public PoolingType DefaultPooling => PoolingType.Mean;

    private ModernBertEmbeddingPipeline(ModernBertCheckpoint checkpoint) => _checkpoint = checkpoint;

    /// <summary>Loads the pipeline from a GGUF file. The caller disposes the result.</summary>
    public static ModernBertEmbeddingPipeline Load(string path) => new(ModernBertCheckpoint.Open(path));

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
            var ids = Frame(_checkpoint.Tokenizer.Encode(request.Inputs[i]), _checkpoint.Bos, _checkpoint.Eos, _checkpoint.Encoder.MaxSequenceLength);
            tokens += ids.Length;
            var v = _checkpoint.Encoder.Pool(ids);
            if (request.Normalize) TensorPrimitives.Divide(v, MathF.Sqrt(TensorPrimitives.SumOfSquares(v)), v);
            data.Add(new EmbeddingData { Index = i, Vector = v });
        }
        return new EmbeddingResult(ModelName, data, tokens, tokens);
    }

    public void Dispose() => _checkpoint.Dispose();
}
