using System.Text.Json;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.ForwardPass;

/// <summary>
/// Encoder embedding goldens: the GGUF encoder pipeline against llama-server's <c>/v1/embeddings</c> at llama.cpp 36d818e16, both sides
/// L2-normalised (the server's default <c>embd_normalize</c> 2). Vectors, not logits: the token ids are compared first (llama-tokenize), then
/// each vector (max absolute difference and cosine). Real weights; a missing checkpoint skips loudly with the file name wanted.
/// Goldens live in <c>EmbeddingGoldens/</c>, one JSON file per receipt.
/// </summary>
public sealed class EncoderEmbeddingGoldenTests : HeavyTestBase
{
    private static string? RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null && !File.Exists(Path.Combine(dir, "CLAUDE.md"))) dir = Path.GetDirectoryName(dir);
        return dir;
    }

    private static string? GoldensDir() =>
        RepoRoot() is { } root ? Path.Combine(root, "tests", "OpenTail.Stingray.Tests.ForwardPass", "EmbeddingGoldens") : null;

    /// <summary>
    /// Named entry for nomic-embed-text v1.5 (nomic-bert, F16, revision 0188c9bf): NeoX rotary, SwiGLU FFN, no position table, mean pooling.
    /// Checked on three texts (short, the France sentence, a passage of about 60 tokens).
    /// </summary>
    [Fact]
    public void NomicBert_F16_EmbeddingMatchesTheRecordedReference() => AssertEmbeddingGolden("nomic-bert.embedding.json", maxAbsDiff: 1e-4, minCosine: 0.9999);

    /// <summary>
    /// Named entry for jina-embeddings-v2-base-en (jina-bert-v2, Q8_0, ggml-org revision c4e88d96): ALiBi attention (bidirectional),
    /// GELU-gated FFN, no position table, mean pooling. Same three texts. The reference quantises activations for Q8_0 matmuls and this engine
    /// dequantises to F32, so the tolerance is the measured quantisation gap (see the plan), not the nomic F16 bound.
    /// </summary>
    [Fact]
    public void JinaBertV2_Q8_EmbeddingMatchesTheRecordedReference() => AssertEmbeddingGolden("jina-bert-v2.embedding.json", maxAbsDiff: JinaMaxAbsDiff, minCosine: JinaMinCosine);

    /// <summary>
    /// The same weights as F16 (llama-quantize from the Q8_0 file), against the F16 reference: the nomic bound. This is the check that the
    /// ALiBi and GELU-gated arithmetic is right; the Q8 test below only adds the quantisation effect.
    /// </summary>
    /// <remarks>The max-difference bound is 4e-5, not the nomic 1e-4: the correct port sits at 1.7e-5 to 2.5e-5, and the erf-GELU mutant
    /// (tanh form replaced) moves the embeddings to 4.9e-5 to 5.1e-5, which a 1e-4 bound does not see.</remarks>
    [Fact]
    public void JinaBertV2_F16_EmbeddingMatchesTheRecordedReference() => AssertEmbeddingGolden("jina-bert-v2.f16.embedding.json", maxAbsDiff: 4e-5, minCosine: 0.9999);

    /// <summary>
    /// Named entry for the GGUF <c>bert</c> family (bge-small-en-v1.5, F16, CompendiumLabs revision d32f8c04, CLS pooling, MIT). llama.cpp's
    /// BERT graph uses the tanh GELU, so the GGUF loader selects it (<see cref="EncoderConfig.GeluTanh"/>); the HF path keeps erf. With the erf
    /// form the first text differs by 3.4e-4 (over this bound). The bound is the nomic F16 bound: the remaining 3.6e-5 to 5.7e-5 is the F16
    /// reference's own noise, the same size as the nomic F16 golden.
    /// </summary>
    [Fact]
    public void BertGguf_BgeSmall_F16_EmbeddingMatchesTheRecordedReference() => AssertEmbeddingGolden("bert-bge-small.f16.embedding.json", maxAbsDiff: 1e-4, minCosine: 0.9999);

    /// <summary>
    /// Named entry for EmbeddingGemma (gemma-embedding, Q8_0, ggml-org revision 0f741b5a): pre-norm RMS blocks, per-head QK norms, NEOX
    /// rotary with a base per layer type, a symmetric 512 sliding window on five of six layers, GeGLU, mean pooling and the dense head.
    /// Four texts: three short ones, and one of 461 tokens (past the 256-key window). The bound is the reference's own Q8_0 gap (its Q8_0 output
    /// against its F16 output on these texts: maxAbs 0.0031 to 0.0033, cosine 0.99965 to 0.99972); ours sits at the same distance.
    /// </summary>
    [Fact]
    public void GemmaEmbedding_Q8_EmbeddingMatchesTheRecordedReference() => AssertEmbeddingGolden("gemma-embedding.embedding.json", maxAbsDiff: 3.5e-3, minCosine: 0.9995);

    /// <summary>EmbeddingGemma 2 Q8, including a 587-token input beyond the local attention window.</summary>
    [Fact]
    public void GemmaEmbedding2_Q8_EmbeddingMatchesTheRecordedReference() =>
        AssertEmbeddingGolden("gemma-embedding2.embedding.json", maxAbsDiff: 2.2e-3, minCosine: 0.9998);

    [Fact]
    public void GemmaEmbedding2_Bf16_EmbeddingMatchesTheRecordedReference() =>
        AssertEmbeddingGolden("gemma-embedding2.bf16.embedding.json", maxAbsDiff: 4e-4, minCosine: 0.999995);

    [Fact]
    public void GemmaEmbedding2_RequestedDimensionsTruncateAndNormalizeTheFullVector()
    {
        string file = "embeddinggemma-2-Q8_0.gguf";
        string? path = ModelLocator.FindDeep(file);
        Assert.SkipWhen(path is null, ModelLocator.DescribeMiss([file], ModelLocator.Roots()));
        using var pipeline = GemmaEmbeddingPipeline.LoadGguf(path!);
        var request = new EmbeddingRequest { Inputs = ["What causes ocean tides?"], Normalize = false };
        var full = pipeline.Embed(request).Data[0].Vector;
        foreach (int size in new[] { 128, 256, 512 })
        {
            var raw = pipeline.Embed(request with { Dimensions = size }).Data[0].Vector;
            Assert.Equal(full[..size], raw);
            var normalized = pipeline.Embed(request with { Dimensions = size, Normalize = true }).Data[0].Vector;
            Assert.Equal(size, normalized.Length);
            Assert.InRange(EmbeddingNormalizer.CosineSimilarity(raw, normalized), 0.99999f, 1.00001f);
            Assert.InRange(normalized.Sum(x => x * x), 0.99999f, 1.00001f);
        }
        Assert.Throws<NotSupportedException>(() => pipeline.Embed(request with { Dimensions = 123 }));
        Assert.Throws<NotSupportedException>(() => pipeline.Embed(request with { Pooling = PoolingType.Cls }));
    }

    /// <summary>
    /// The same weights as F16 (llama-quantize from the Q8_0 file), against the F16 reference: the arithmetic check. Measured maxAbs 3.4e-5 to 5.2e-5
    /// and cosine 0.9999999 to 1.0 on the four texts (the F16 noise floor, as nomic and jina); the 461-token text exercises the sliding window.
    /// </summary>
    [Fact]
    public void GemmaEmbedding_F16_EmbeddingMatchesTheRecordedReference() => AssertEmbeddingGolden("gemma-embedding.f16.embedding.json", maxAbsDiff: 1e-4, minCosine: 0.9999);

    /// <summary>
    /// Jina Q8_0 tolerance: the reference's own Q8_0 gap (its Q8_0 output against its F16 output on the same texts) is maxAbs 0.0032 and
    /// cosine 0.99966 (plan step 8). Our Q8 output sits at that same distance from the Q8 reference, so the bound is that gap with a margin.
    /// </summary>
    private const double JinaMaxAbsDiff = 3.5e-3;
    private const double JinaMinCosine = 0.9995;

    private static void AssertEmbeddingGolden(string goldenFile, double maxAbsDiff, double minCosine)
    {
        var dir = GoldensDir();
        string? file = dir is null ? null : Path.Combine(dir, goldenFile);
        Assert.SkipWhen(file is null || !File.Exists(file), "no embedding golden to run");

        using var doc = JsonDocument.Parse(File.ReadAllBytes(file!));
        var root = doc.RootElement;
        string fileName = root.GetProperty("model").GetProperty("fileName").GetString()!;
        var path = ModelLocator.FindDeep(fileName);
        Assert.SkipWhen(path is null, ModelLocator.DescribeMiss([fileName], ModelLocator.Roots()));

        string arch = root.TryGetProperty("architecture", out var ar) ? ar.GetString() ?? "" : "";
        using var session = GoldenSession.Open(path!, arch);
        var report = new List<string>();
        var vectors = new Dictionary<string, float[]>();
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            string text = c.GetProperty("text").GetString()!;
            int[] expectedIds = c.GetProperty("tokenIds").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            float[] expected = c.GetProperty("embedding").EnumerateArray().Select(e => e.GetSingle()).ToArray();

            int[] ids = session.Tokenize(text);
            Assert.True(ids.SequenceEqual(expectedIds),
                $"{name}: token ids differ from llama-tokenize. ours [{string.Join(", ", ids)}] expected [{string.Join(", ", expectedIds)}]");

            float[] actual = session.Vector(text);
            vectors.Add(name, actual);
            Assert.Equal(expected.Length, actual.Length);

            double maxAbs = 0, dot = 0, normA = 0, normB = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(actual[i] - expected[i]));
                dot += (double)actual[i] * expected[i];
                normA += (double)actual[i] * actual[i];
                normB += (double)expected[i] * expected[i];
            }
            double cosine = dot / Math.Sqrt(normA * normB);
            report.Add($"{name}: tokens={ids.Length} dims={expected.Length} maxAbsDiff={maxAbs:G3} cosine={cosine:F7}");
            Assert.True(maxAbs <= maxAbsDiff && cosine >= minCosine,
                $"{name}: embedding differs from llama-server (maxAbsDiff {maxAbs:G3} > {maxAbsDiff:G3} or cosine {cosine:F7} < {minCosine}).");
        }
        if (arch == "gemma-embedding2" && vectors.TryGetValue("query", out var query) &&
            vectors.TryGetValue("relevant", out var relevant) && vectors.TryGetValue("unrelated", out var unrelated))
        {
            Assert.True(EmbeddingNormalizer.CosineSimilarity(query, relevant) >
                EmbeddingNormalizer.CosineSimilarity(query, unrelated), "The relevant passage must rank above the unrelated passage.");
        }
        foreach (var line in report) Console.WriteLine(line);
    }

    /// <summary>The loaded pipeline for a golden's architecture: its tokenizer (ids as the reference reports them) and its embedding.</summary>
    private sealed class GoldenSession : IDisposable
    {
        private readonly IEmbeddingPipeline _pipeline;
        private readonly Func<string, int[]> _tokenize;

        private GoldenSession(IEmbeddingPipeline pipeline, Func<string, int[]> tokenize)
        {
            _pipeline = pipeline;
            _tokenize = tokenize;
        }

        public static GoldenSession Open(string path, string arch)
        {
            if (arch is "gemma-embedding" or "gemma-embedding2")
            {
                var gemma = GemmaEmbeddingPipeline.LoadGguf(path);
                return new GoldenSession(gemma, gemma.Tokenize);
            }
            var hf = HfEncoderEmbeddingPipeline.LoadGguf(path);
            return new GoldenSession(hf, t => hf.Tokenizer.Encode(t, hf.MaxSequenceLength).Ids);
        }

        public int[] Tokenize(string text) => _tokenize(text);

        public float[] Vector(string text) =>
            _pipeline.Embed(new EmbeddingRequest { Inputs = [text], Normalize = true }).Data[0].Vector;

        public void Dispose() => _pipeline.Dispose();
    }
}
