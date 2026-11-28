using System.Text.Json;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.ForwardPass;

/// <summary>
/// Encoder embedding golden: the GGUF encoder pipeline against llama-server's <c>/embedding</c> at llama.cpp 36d818e16, both sides L2-normalised
/// (the server's default <c>embd_normalize</c> 2). Vectors, not logits: the token ids are compared first (llama-tokenize), then each vector
/// (max absolute difference and cosine). Real weights; a missing checkpoint skips loudly with the file name wanted.
/// Goldens live in <c>EmbeddingGoldens/</c>, one JSON file per receipt.
/// </summary>
public sealed class EncoderEmbeddingGoldenTests : HeavyTestBase
{
    /// <summary>Largest per-component difference allowed between two L2-normalised vectors.</summary>
    private const double MaxAbsDiff = 1e-4;

    /// <summary>Smallest cosine allowed between the two vectors.</summary>
    private const double MinCosine = 0.9999;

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
    public void NomicBert_F16_EmbeddingMatchesTheRecordedReference()
    {
        var dir = GoldensDir();
        string? file = dir is null ? null : Path.Combine(dir, "nomic-bert.embedding.json");
        Assert.SkipWhen(file is null || !File.Exists(file), "no embedding golden to run");

        using var doc = JsonDocument.Parse(File.ReadAllBytes(file!));
        var root = doc.RootElement;
        string fileName = root.GetProperty("model").GetProperty("fileName").GetString()!;
        var path = ModelLocator.FindDeep(fileName);
        Assert.SkipWhen(path is null, ModelLocator.DescribeMiss([fileName], ModelLocator.Roots()));

        using var pipeline = HfEncoderEmbeddingPipeline.LoadGguf(path!);
        var report = new List<string>();
        foreach (var c in root.GetProperty("cases").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            string text = c.GetProperty("text").GetString()!;
            int[] expectedIds = c.GetProperty("tokenIds").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            float[] expected = c.GetProperty("embedding").EnumerateArray().Select(e => e.GetSingle()).ToArray();

            int[] ids = pipeline.Tokenizer.Encode(text, pipeline.MaxSequenceLength).Ids;
            Assert.True(ids.SequenceEqual(expectedIds),
                $"{name}: token ids differ from llama-tokenize. ours [{string.Join(", ", ids)}] expected [{string.Join(", ", expectedIds)}]");

            float[] actual = pipeline.Embed(new EmbeddingRequest { Inputs = [text], Normalize = true }).Data[0].Vector;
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
            Assert.True(maxAbs <= MaxAbsDiff && cosine >= MinCosine,
                $"{name}: embedding differs from llama-server (maxAbsDiff {maxAbs:G3} > {MaxAbsDiff:G3} or cosine {cosine:F7} < {MinCosine}).");
        }
        foreach (var line in report) Console.WriteLine(line);
    }
}
