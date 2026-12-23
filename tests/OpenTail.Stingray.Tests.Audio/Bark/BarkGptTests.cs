using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark stage B2 (docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md): the causal GPT maths checked by hand, and the semantic
/// stage on the real checkpoint (shapes, finiteness, determinism). Skips visibly when the checkpoint is absent.
/// </summary>
public sealed class BarkGptTests
{
    [Fact]
    public void LayerNorm_WithoutBias_CentresAndScales()
    {
        // x = [1, 2, 3, 4]: mean 2.5, variance 1.25; the first output is (1 - 2.5) / sqrt(1.25 + 1e-5), weight 1.
        float[] y = BarkCausalGpt.LayerNorm([1f, 2f, 3f, 4f], [1f, 1f, 1f, 1f]);
        float expected = (1f - 2.5f) / MathF.Sqrt(1.25f + 1e-5f);
        Assert.InRange(y[0], expected - 1e-4f, expected + 1e-4f);
        Assert.InRange(y.Sum(), -1e-4f, 1e-4f);
    }

    [Fact]
    public void Gelu_MatchesTheExactErfForm()
    {
        // GELU(0) = 0; GELU(1) = 0.5 * (1 + erf(1 / sqrt 2)) = 0.8413447.
        float[] v = [0f, 1f, -1f];
        OpenTail.Stingray.Cpu.ErfGelu.InPlace(v);
        Assert.Equal(0f, v[0], 5);
        Assert.Equal(0.8413447f, v[1], 4);
        Assert.Equal(-0.1586553f, v[2], 4);
    }

    private static string? CheckpointPath()
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\tts\bark-small\pytorch_model.bin";
        return File.Exists(path) ? path : null;
    }

    [Fact]
    public void SemanticStage_RealCheckpoint_StepsAreFiniteAndDeterministic()
    {
        string? path = CheckpointPath();
        Assert.SkipUnless(path is not null, "Bark checkpoint not found (set STINGRAY_BARK_BIN).");

        var tensors = TorchCheckpointReader.Read(path!);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "semantic.", vocabIn: BarkArchitecture.SemanticInputVocab, vocabOut: BarkArchitecture.SemanticOutputVocab);

        var a = gpt.NewState();
        float[] first = gpt.Step(129599, a);   // the semantic model's infer token is near the top of its input vocabulary
        float[] second = gpt.Step(10, a);
        Assert.Equal(BarkArchitecture.SemanticOutputVocab, first.Length);
        Assert.All(first, v => Assert.True(float.IsFinite(v)));
        Assert.All(second, v => Assert.True(float.IsFinite(v)));
        Assert.Equal(2, a.Position);

        var b = gpt.NewState();
        float[] again = gpt.Step(129599, b);
        Assert.Equal(first, again);
    }
    [Fact]
    public void CoarseStage_RealCheckpoint_StepIsFiniteAndHasTheCoarseVocabulary()
    {
        string? path = CheckpointPath();
        Assert.SkipUnless(path is not null, "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
        var tensors = TorchCheckpointReader.Read(path!);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "coarse_acoustics.", vocabIn: BarkArchitecture.CoarseInputVocab, vocabOut: BarkArchitecture.CoarseOutputVocab);
        float[] logits = gpt.Step(5, gpt.NewState());
        Assert.Equal(BarkArchitecture.CoarseOutputVocab, logits.Length);
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void SemanticStage_Prefill_MatchesTheStepLoopOnTheRealCheckpoint()
    {
        string? path = CheckpointPath();
        Assert.SkipUnless(path is not null, "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
        var tensors = TorchCheckpointReader.Read(path!);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "semantic.", vocabIn: BarkArchitecture.SemanticInputVocab, vocabOut: BarkArchitecture.SemanticOutputVocab,
            quantizeQ8: false);
        int[] tokens = Enumerable.Range(0, 40).Select(i => (i * 977 + 13) % 10000).ToArray();

        var stepped = gpt.NewState();
        float[] last = [];
        foreach (int t in tokens) last = gpt.Step(t, stepped);

        var prefilled = gpt.NewState();
        float[] prefillLast = gpt.Prefill(gpt.TokenEmbeddings(tokens), prefilled);
        Assert.Equal(tokens.Length, prefilled.Position);

        float maxDiff = 0f;
        for (int v = 0; v < last.Length; v++) maxDiff = MathF.Max(maxDiff, MathF.Abs(last[v] - prefillLast[v]));
        Assert.True(maxDiff < 1e-3f, $"prefill logits differ from the step loop by {maxDiff}");

        // The caches agree too: one more token from each state gives the same logits.
        float[] nextStepped = gpt.Step(42, stepped);
        float[] nextPrefilled = gpt.Step(42, prefilled);
        float nextDiff = 0f;
        for (int v = 0; v < nextStepped.Length; v++) nextDiff = MathF.Max(nextDiff, MathF.Abs(nextStepped[v] - nextPrefilled[v]));
        Assert.True(nextDiff < 1e-3f, $"the caches differ: the next logits differ by {nextDiff}");
    }

    /// <summary>
    /// The Q8_0 path: prefill and the step loop do not agree to float rounding, because the attention of prefill (a GEMM) and of
    /// a step (managed dot products) round differently, and Q8_0 activation quantization turns a 1e-6 difference into whole
    /// quantization steps in some elements. What must agree exactly is the matvec: layer 0's keys and values depend on the
    /// normalised embeddings and the Q8_0 projections only, so those caches are bit-identical. The logits then agree to Q8_0 error.
    /// </summary>
    [Fact]
    public void SemanticStage_Prefill_Q8_MatchesTheStepLoopWithinQ8Error()
    {
        string? path = CheckpointPath();
        Assert.SkipUnless(path is not null, "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
        var tensors = TorchCheckpointReader.Read(path!);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "semantic.", vocabIn: BarkArchitecture.SemanticInputVocab, vocabOut: BarkArchitecture.SemanticOutputVocab,
            quantizeQ8: true);
        Assert.True(gpt.Quantized);
        int[] tokens = Enumerable.Range(0, 40).Select(i => (i * 977 + 13) % 10000).ToArray();

        var stepped = gpt.NewState();
        float[] last = [];
        foreach (int t in tokens) last = gpt.Step(t, stepped);

        var prefilled = gpt.NewState();
        float[] prefillLast = gpt.Prefill(gpt.TokenEmbeddings(tokens), prefilled);
        Assert.Equal(tokens.Length, prefilled.Position);

        for (int h = 0; h < BarkArchitecture.Heads; h++)
            Assert.True(stepped.Layers[0].Keys(h).SequenceEqual(prefilled.Layers[0].Keys(h)), "layer 0 keys differ between prefill and the step loop");
        for (int h = 0; h < BarkArchitecture.Heads; h++)
            Assert.True(stepped.Layers[0].Values(h).SequenceEqual(prefilled.Layers[0].Values(h)), "layer 0 values differ between prefill and the step loop");

        double sqDiff = 0, sqRef = 0;
        for (int v = 0; v < last.Length; v++)
        {
            double e = last[v] - prefillLast[v];
            sqDiff += e * e;
            sqRef += (double)last[v] * last[v];
        }
        double relRms = Math.Sqrt(sqDiff / sqRef);
        Console.WriteLine($"BARK_Q8 prefill vs step: relative RMS logit diff {relRms:E3}, argmax equal {ArgMaxOf(last) == ArgMaxOf(prefillLast)}");
        Assert.True(relRms < 0.05, $"prefill logits differ from the step loop by relative RMS {relRms:E3}");
    }

    private static int ArgMaxOf(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++) if (v[i] > v[best]) best = i;
        return best;
    }
}
