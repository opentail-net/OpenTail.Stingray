using System.Text.Json;
using System.Numerics.Tensors;
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.Embeddings;

/// <summary>
/// The <c>modern-bert</c> embedding route against llama-server 36d818e16 <c>/v1/embeddings</c> with <c>--embedding --pooling mean</c> on the
/// gte-reranker-modernbert F16 GGUF (plan "Embedding route", steps 11 to 13). The fixture <c>Fixtures/modernbert-embedding-llama.json</c>
/// holds the framed ids and the unit-norm vectors for three inputs. The weights are looked up at <c>STINGRAY_MODERNBERT_GGUF</c> or
/// <c>F:\_models\embed\gte-reranker-modernbert</c>; without them the weight tests skip visibly. <see cref="Frame_EqualsTheReferenceInput"/> needs
/// no weights.
/// </summary>
public sealed class ModernBertEmbeddingGoldenTests
{
    /// <summary>Largest allowed |component - llama-server| for the unit-norm vectors. Measured 2026-11-29: 1.39e-5 on the three inputs.</summary>
    private const double MaxAbsTolerance = 1e-4;

    /// <summary>Smallest allowed cosine with llama-server's vector. Measured 2026-11-29: 0.99999988 on the three inputs.</summary>
    private const double MinCosine = 0.99999;

    private const int Bos = 50281, Eos = 50282, MaxSequenceLength = 8192;

    private static string? FindGguf()
    {
        string? env = Environment.GetEnvironmentVariable("STINGRAY_MODERNBERT_GGUF");
        if (env is { Length: > 0 } && File.Exists(env)) return env;
        const string local = @"F:\_models\embed\gte-reranker-modernbert\gte-reranker-modernbert-base-f16.gguf";
        return File.Exists(local) ? local : null;
    }

    private static JsonDocument Fixture() =>
        JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "modernbert-embedding-llama.json")));

    [Fact]
    public void Frame_EqualsTheReferenceInput()
    {
        using var fx = Fixture();
        foreach (var item in fx.RootElement.GetProperty("items").EnumerateArray())
        {
            int[] framed = item.GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int[] core = framed[1..^1];
            Assert.Equal(framed, ModernBertEmbeddingPipeline.Frame(core, Bos, Eos, MaxSequenceLength));
        }
    }

    [Fact]
    public void Frame_CutsTheTextToFitTheContext()
    {
        int[] core = Enumerable.Range(100, 10).ToArray();
        int[] framed = ModernBertEmbeddingPipeline.Frame(core, Bos, Eos, 6);
        Assert.Equal(new[] { Bos, 100, 101, 102, 103, Eos }, framed);
    }

    [Fact]
    public void Routing_ModernBertGgufIsTheEmbeddingPipeline()
    {
        string? gguf = FindGguf();
        Assert.SkipUnless(gguf != null, "gte-reranker-modernbert F16 GGUF not found (set STINGRAY_MODERNBERT_GGUF)");

        using var pipeline = EncoderPipelineFactory.CreateEmbedding(gguf!);
        Assert.IsType<ModernBertEmbeddingPipeline>(pipeline);
        Assert.Equal(768, pipeline.EmbeddingDimensions);
        Assert.Equal(PoolingType.Mean, pipeline.DefaultPooling);
    }

    [Fact]
    public void Embeddings_MatchLlamaServer()
    {
        string? gguf = FindGguf();
        Assert.SkipUnless(gguf != null, "gte-reranker-modernbert F16 GGUF not found (set STINGRAY_MODERNBERT_GGUF)");

        using var fx = Fixture();
        var items = fx.RootElement.GetProperty("items").EnumerateArray().ToArray();
        string[] texts = items.Select(i => i.GetProperty("text").GetString()!).ToArray();

        using var pipeline = EncoderPipelineFactory.CreateEmbedding(gguf!);
        var result = pipeline.Embed(new EmbeddingRequest { Inputs = texts });

        Assert.Equal(fx.RootElement.GetProperty("prompt_tokens").GetInt32(), result.PromptTokens);
        Assert.Equal(items.Length, result.Data.Count);

        double maxAbs = 0, minCos = 1;
        for (int i = 0; i < items.Length; i++)
        {
            float[] reference = items[i].GetProperty("embedding").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            float[] ours = result.Data[i].Vector;
            Assert.Equal(reference.Length, ours.Length);
            for (int k = 0; k < ours.Length; k++) maxAbs = Math.Max(maxAbs, Math.Abs(ours[k] - reference[k]));
            double cos = TensorPrimitives.Dot(ours, reference) / (Math.Sqrt(TensorPrimitives.SumOfSquares(ours)) * Math.Sqrt(TensorPrimitives.SumOfSquares(reference)));
            minCos = Math.Min(minCos, cos);
        }
        Assert.True(maxAbs <= MaxAbsTolerance, $"largest |component - llama-server| is {maxAbs:G6}, tolerance {MaxAbsTolerance}");
        Assert.True(minCos >= MinCosine, $"smallest cosine with llama-server is {minCos:G8}, minimum {MinCosine}");
    }
}
