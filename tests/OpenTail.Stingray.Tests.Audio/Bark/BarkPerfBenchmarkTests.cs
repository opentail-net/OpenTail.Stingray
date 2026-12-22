using System.Diagnostics;
using OpenTail.Stingray.Audio.Bark;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark performance benchmark (docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md, performance pass). Times each stage of
/// the real pipeline on a realistic two-sentence text. Gated: set STINGRAY_RUN_BARK_PERF=1 (it takes minutes); the
/// number of repeats is STINGRAY_BARK_PERF_RUNS (default 1). Prints one line per run and stage.
/// </summary>
public sealed class BarkPerfBenchmarkTests
{
    private const string Text =
        "Bark can now read a longer passage of ordinary English. Each sentence is turned into semantic tokens, then into coarse and fine codes.";

    [Fact]
    public void StageTimings_RealCheckpoint()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_BARK_PERF") == "1", "set STINGRAY_RUN_BARK_PERF=1 to run the Bark benchmark.");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_BARK_DIR") ?? @"F:\_models\tts\bark-small";
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "pytorch_model.bin")), "Bark checkpoint directory not found (set STINGRAY_BARK_DIR).");
        int runs = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_BARK_PERF_RUNS"), out int r) && r > 0 ? r : 1;

        var clock = Stopwatch.StartNew();
        var pipeline = BarkPipeline.Load(dir);
        Console.WriteLine($"bark-perf load: {clock.Elapsed.TotalSeconds:F1} s");

        for (int run = 1; run <= runs; run++)
        {
            var rng = new Random(0);
            var t = Stopwatch.StartNew();
            int[] semantic = pipeline.GenerateSemantic(Text, rng);
            double semS = t.Elapsed.TotalSeconds; t.Restart();
            int[] coarse = pipeline.GenerateCoarse(semantic, rng);
            double coarseS = t.Elapsed.TotalSeconds; t.Restart();
            int[][] fine = pipeline.GenerateFine(coarse, rng);
            double fineS = t.Elapsed.TotalSeconds; t.Restart();
            float[] pcm = BarkCodec.Decode(pipeline.CodecWeights, fine);
            double codecS = t.Elapsed.TotalSeconds;
            double total = semS + coarseS + fineS + codecS;
            Console.WriteLine($"bark-perf run {run}: semantic {semS:F1} s ({semantic.Length} tokens), coarse {coarseS:F1} s ({coarse.Length}), " +
                $"fine {fineS:F1} s ({fine[0].Length} frames), codec {codecS:F1} s; total {total:F1} s for {pcm.Length / (double)BarkCodec.SampleRate:F2} s of audio");
        }
    }

    /// <summary>Per-operation timings on the real checkpoint: the prompt prefill, one decode step, the fine window and GELU.</summary>
    [Fact]
    public void MicroTimings_RealCheckpoint()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_BARK_PERF") == "1", "set STINGRAY_RUN_BARK_PERF=1 to run the Bark benchmark.");
        string dir = Environment.GetEnvironmentVariable("STINGRAY_BARK_DIR") ?? @"F:\_models\tts\bark-small";
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "pytorch_model.bin")), "Bark checkpoint directory not found (set STINGRAY_BARK_DIR).");
        var tensors = TorchCheckpointReader.Read(Path.Combine(dir, "pytorch_model.bin"));
        var coarse = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "coarse_acoustics.", vocabIn: BarkArchitecture.CoarseInputVocab, vocabOut: BarkArchitecture.CoarseOutputVocab);
        var fine = BarkFineModel.Load(name => tensors[name].Data, name => tensors.ContainsKey(name));
        int[] prompt = Enumerable.Range(0, 887).Select(i => (i * 131 + 7) % BarkArchitecture.CoarseInputVocab).ToArray();
        float[] promptEmb = coarse.TokenEmbeddings(prompt);
        int[][] frames = Enumerable.Range(0, BarkArchitecture.BlockSize).Select(f => Enumerable.Range(0, 8).Select(c => (f * 17 + c * 101) % 1024).ToArray()).ToArray();

        for (int rep = 1; rep <= 3; rep++)
        {
            var t = Stopwatch.StartNew();
            var st = coarse.NewState();
            coarse.Prefill(promptEmb, st);
            double prefillS = t.Elapsed.TotalSeconds; t.Restart();
            for (int s = 0; s < 60; s++) coarse.Step(s % 1000, st);
            double stepsS = t.Elapsed.TotalSeconds; t.Restart();
            fine.Logits(frames, 2);
            double fineS = t.Elapsed.TotalSeconds; t.Restart();
            float[] gelu = new float[887 * 3072];
            for (int i = 0; i < gelu.Length; i++) gelu[i] = (i % 7) * 0.3f - 1f;
            OpenTail.Stingray.Audio.PersonaPlex.MimiCodecDecoder.GeluErfInPlace(gelu);
            double geluS = t.Elapsed.TotalSeconds;
            Console.WriteLine($"bark-micro {rep}: prefill 887 tokens {prefillS * 1000:F0} ms; 60 decode steps {stepsS * 1000:F0} ms ({stepsS * 1000 / 60:F1} ms each); " +
                $"fine window 1024 frames {fineS * 1000:F0} ms; GELU 887x3072 {geluS * 1000:F0} ms");
        }
    }
}
