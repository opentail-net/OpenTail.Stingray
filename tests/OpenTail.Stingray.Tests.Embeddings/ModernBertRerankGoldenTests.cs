using System.Text.Json;
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.Embeddings;

/// <summary>
/// The <c>modern-bert</c> cross-encoder reranker against llama-server 36d818e16 <c>/v1/rerank</c> on the gte-reranker-modernbert F16 GGUF
/// (plan <c>docs/2-coverage/2026-11-29-modernbert-port-plan.md</c>, steps 3, 6 and 8). The fixture
/// <c>Fixtures/modernbert-rerank-llama.json</c> holds the reference core token ids, the framed input ids and the scores for two
/// queries. The weights are looked up at <c>STINGRAY_MODERNBERT_GGUF</c> or <c>F:\_models\embed\gte-reranker-modernbert</c>; without them the
/// weight test skips (visibly). <see cref="Frame_EqualsTheReferenceRerankInput"/> needs no weights.
/// </summary>
public sealed class ModernBertRerankGoldenTests
{
    /// <summary>Largest allowed |score - reference| for F16 weights. Measured on this machine: see the plan log (2026-11-29).</summary>
    private const double ScoreTolerance = 2e-3;

    private const int Bos = 50281, Eos = 50282;

    private static string? FindGguf()
    {
        string? env = Environment.GetEnvironmentVariable("STINGRAY_MODERNBERT_GGUF");
        if (env is { Length: > 0 } && File.Exists(env)) return env;
        const string local = @"F:\_models\embed\gte-reranker-modernbert\gte-reranker-modernbert-base-f16.gguf";
        return File.Exists(local) ? local : null;
    }

    private static JsonDocument Fixture() =>
        JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "modernbert-rerank-llama.json")));

    private static int[] Ids(JsonElement arr) => arr.EnumerateArray().Select(e => e.GetInt32()).ToArray();

    [Fact]
    public void Frame_EqualsTheReferenceRerankInput()
    {
        using var fx = Fixture();
        foreach (var query in fx.RootElement.GetProperty("queries").EnumerateArray())
        {
            int[] q = Ids(query.GetProperty("query_core_ids"));
            foreach (var doc in query.GetProperty("documents").EnumerateArray())
            {
                int[] framed = ModernBertRerankPipeline.Frame(q, Ids(doc.GetProperty("core_ids")), Bos, Eos, 8192);
                Assert.Equal(Ids(doc.GetProperty("input_ids")), framed);
            }
        }
    }

    [Fact]
    public void FirstQuery_ScoresAndOrderMatchLlamaServer()
    {
        AssertScoresMatch("queries[0]");
    }

    [Fact]
    public void SecondQuery_ScoresAndOrderMatchLlamaServer()
    {
        AssertScoresMatch("queries[1]");
    }

    private static void AssertScoresMatch(string which)
    {
        string? gguf = FindGguf();
        Assert.SkipUnless(gguf != null, "gte-reranker-modernbert F16 GGUF not found (set STINGRAY_MODERNBERT_GGUF)");

        using var fx = Fixture();
        var query = fx.RootElement.GetProperty("queries")[which == "queries[0]" ? 0 : 1];
        string q = query.GetProperty("query").GetString()!;
        var refDocs = query.GetProperty("documents").EnumerateArray().ToArray();
        var docs = refDocs.Select(d => d.GetProperty("text").GetString()!).ToArray();

        using var pipeline = ModernBertRerankPipeline.Load(gguf!);
        var result = pipeline.Rerank(new RerankRequest { Query = q, Documents = docs, ReturnDocuments = false });

        double maxDiff = 0;
        var scoreByIndex = new double[docs.Length];
        foreach (var r in result.Results)
        {
            scoreByIndex[r.Index] = r.RelevanceScore;
            double refScore = refDocs[r.Index].GetProperty("relevance_score").GetDouble();
            maxDiff = Math.Max(maxDiff, Math.Abs(r.RelevanceScore - refScore));
        }
        Assert.True(maxDiff <= ScoreTolerance, $"{which}: largest |score - llama-server| is {maxDiff:G6}, tolerance {ScoreTolerance}");

        int[] expectedOrder = Enumerable.Range(0, docs.Length)
            .OrderByDescending(i => refDocs[i].GetProperty("relevance_score").GetDouble()).ToArray();
        Assert.Equal(expectedOrder, result.Results.Select(r => r.Index).ToArray());

        Assert.Equal(query.GetProperty("total_tokens").GetInt32(), result.TotalTokens);
    }
}
