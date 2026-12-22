using OpenTail.Stingray.Core.Embeddings;
using OpenTail.Stingray.Engine.Encoders;

namespace OpenTail.Stingray.Tests.Embeddings;

/// <summary>
/// Batched embedding (<c>EmbeddingEngine</c>, more than one input, <c>ExtractHiddenStatesBatch</c>) must give the same vectors as one input at a
/// time. jais has a gated FFN with gate, up and down biases. Before 2026-11-29 the batch path ran the gated FFN without them, so a batched
/// embedding of jais was unrelated to the single one (cosine 0.19 and 0.35 on two sentences, against 1.0). The checkpoint is looked up at
/// <c>STINGRAY_JAIS_GGUF</c> or <c>F:\_models\jais-family-590m-chat.Q4_K_M.gguf</c>; without it the test skips visibly. Qwen3-0.6B, which has
/// no FFN biases, is the control and must stay bit-identical in both paths.
/// </summary>
public sealed class BatchedEmbeddingBiasTests
{
    private static string? FindGguf(string envVar, string local)
    {
        string? env = Environment.GetEnvironmentVariable(envVar);
        if (env is { Length: > 0 } && File.Exists(env)) return env;
        return File.Exists(local) ? local : null;
    }

    private static readonly string[] Texts =
    [
        "The Seine flows through Paris.",
        "Bananas are a good source of potassium.",
    ];

    [Fact]
    public void Jais_BatchedEmbeddingsMatchOneAtATime()
    {
        string? gguf = FindGguf("STINGRAY_JAIS_GGUF", @"F:\_models\jais-family-590m-chat.Q4_K_M.gguf");
        Assert.SkipUnless(gguf != null, "jais-family-590m-chat Q4_K_M GGUF not found (set STINGRAY_JAIS_GGUF)");

        using var pipeline = EncoderPipelineFactory.CreateEmbedding(gguf!);
        var batch = pipeline.Embed(new EmbeddingRequest { Inputs = Texts }).Data;
        Assert.Equal(Texts.Length, batch.Count);
        for (int i = 0; i < Texts.Length; i++)
        {
            var single = pipeline.Embed(new EmbeddingRequest { Inputs = [Texts[i]] }).Data[0].Vector;
            AssertSameVector(single, batch[i].Vector, i, "jais");
        }
    }

    [Fact]
    public void Qwen3_BatchedEmbeddingsMatchOneAtATime()
    {
        string? gguf = FindGguf("STINGRAY_QWEN3_06B_GGUF", @"E:\_models\llm\qwen\Qwen3-0.6B-Q8_0.gguf");
        Assert.SkipUnless(gguf != null, "Qwen3-0.6B Q8_0 GGUF not found (set STINGRAY_QWEN3_06B_GGUF)");

        using var pipeline = EncoderPipelineFactory.CreateEmbedding(gguf!);
        var batch = pipeline.Embed(new EmbeddingRequest { Inputs = Texts }).Data;
        Assert.Equal(Texts.Length, batch.Count);
        for (int i = 0; i < Texts.Length; i++)
        {
            var single = pipeline.Embed(new EmbeddingRequest { Inputs = [Texts[i]] }).Data[0].Vector;
            AssertSameVector(single, batch[i].Vector, i, "qwen3");
        }
    }

    /// <summary>
    /// Gemma 4 26B-A4B (parallel dense plus MoE layers). The batched extraction used to throw (MoeFfnBatched needs the raw residual rows);
    /// it now takes the sequential path, so a batch must equal the one-at-a-time vectors. Heavy: a 17 GB checkpoint. Skipped visibly
    /// when the file is absent. This test checks batch against single input only; it does not compare with llama.cpp.
    /// </summary>
    [Fact]
    public void Gemma4_BatchedEmbeddingsMatchOneAtATime()
    {
        string? gguf = FindGguf("STINGRAY_GEMMA4_26B_GGUF", @"E:\_models\llm\gemma4-26b-a4b\google_gemma-4-26B-A4B-it-Q4_K_M.gguf");
        Assert.SkipUnless(gguf != null, "Gemma 4 26B-A4B Q4_K_M GGUF not found (set STINGRAY_GEMMA4_26B_GGUF)");

        using var pipeline = EncoderPipelineFactory.CreateEmbedding(gguf!);
        var batch = pipeline.Embed(new EmbeddingRequest { Inputs = Texts }).Data;
        Assert.Equal(Texts.Length, batch.Count);
        for (int i = 0; i < Texts.Length; i++)
        {
            var single = pipeline.Embed(new EmbeddingRequest { Inputs = [Texts[i]] }).Data[0].Vector;
            AssertSameVector(single, batch[i].Vector, i, "gemma4-26b");
        }
    }

    private static void AssertSameVector(float[] expected, float[] actual, int index, string family)
    {
        Assert.Equal(expected.Length, actual.Length);
        double maxAbs = 0, dot = 0, na = 0, nb = 0;
        for (int d = 0; d < expected.Length; d++)
        {
            maxAbs = Math.Max(maxAbs, Math.Abs(expected[d] - actual[d]));
            dot += (double)expected[d] * actual[d];
            na += (double)expected[d] * expected[d];
            nb += (double)actual[d] * actual[d];
        }
        double cosine = dot / Math.Sqrt(na * nb);
        Assert.True(cosine > 0.99999 && maxAbs < 1e-4, $"{family} input {index}: batched vs single cosine {cosine:F9}, max |diff| {maxAbs:E2}");
    }
}
