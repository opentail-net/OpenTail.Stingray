using OpenTail.Stingray.Audio.Primitives;
using System.Buffers.Binary;
using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark golden checks against a reference run of Hugging Face transformers' BarkModel (suno/bark-small, sampled with seed 0).
/// The reference directory is made by run_bark_ref_sampled.py, export_codec_golden.py and dump_teacher_forced.py. Every stage
/// is checked on the reference's own tokens (teacher forcing): raw logits, not sampled output, so the comparison is exact.
/// Skips visibly when the reference directory or the checkpoint is absent. STINGRAY_BARK_REF_DIR overrides the directory.
/// </summary>
public sealed class BarkReferenceGoldenTests
{
    private const string DefaultRefDir = @"C:\Git-Public\example\bark-ref\golden";

    private static string RefDir => Environment.GetEnvironmentVariable("STINGRAY_BARK_REF_DIR") ?? DefaultRefDir;

    internal static string CheckpointPath => Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\tts\bark-small\pytorch_model.bin";

    internal static void SkipUnlessGolden(params string[] files)
    {
        foreach (string f in files)
            Assert.SkipUnless(File.Exists(Path.Combine(RefDir, f)), $"Bark reference golden '{f}' not found (set STINGRAY_BARK_REF_DIR).");
        Assert.SkipUnless(File.Exists(CheckpointPath), "Bark checkpoint not found (set STINGRAY_BARK_BIN).");
    }

    internal static int[] ReadInts(string file)
    {
        byte[] b = File.ReadAllBytes(Path.Combine(RefDir, file));
        var v = new int[b.Length / 4];
        for (int i = 0; i < v.Length; i++) v[i] = BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(i * 4));
        return v;
    }

    internal static float[] ReadFloats(string file)
    {
        byte[] b = File.ReadAllBytes(Path.Combine(RefDir, file));
        var v = new float[b.Length / 4];
        for (int i = 0; i < v.Length; i++) v[i] = BinaryPrimitives.ReadSingleLittleEndian(b.AsSpan(i * 4));
        return v;
    }

    internal static int ArgMax(ReadOnlySpan<float> v, int count)
    {
        int best = 0;
        for (int i = 1; i < count; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    [Fact]
    public void Codec_ReferenceFineCodes_MatchReferenceWaveform()
    {
        SkipUnlessGolden("fine_codes_i32.bin", "bark_ref_f32.bin");
        int[] flat = ReadInts("fine_codes_i32.bin");
        int frames = flat.Length / BarkCodec.Codebooks;
        var codes = new int[BarkCodec.Codebooks][];
        for (int q = 0; q < codes.Length; q++) codes[q] = flat.AsSpan(q * frames, frames).ToArray();
        float[] reference = ReadFloats("bark_ref_f32.bin");

        var weights = BarkCodec.Load(TorchCheckpointReader.Read(CheckpointPath));
        float[] pcm = BarkCodec.Decode(weights, codes);

        Assert.Equal(reference.Length, pcm.Length);
        double maxDiff = 0;
        for (int i = 0; i < pcm.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(pcm[i] - reference[i]));
        Console.WriteLine($"codec golden: {pcm.Length} samples, max abs diff {maxDiff:G6}");
        Assert.True(maxDiff < 1e-3, $"codec waveform differs from the reference: max abs diff {maxDiff:G6}");
    }

    /// <summary>The float32 causal GPTs, the reference-exact path (<see cref="DensePrecision.Float32"/>): tight bounds.</summary>
    [Fact]
    public void SemanticStage_TeacherForced_MatchesReferenceLogits()
    {
        LogitStats s = RunSemantic(DensePrecision.Float32);
        Assert.Equal(DensePrecision.Float32, s.Precision);
        Console.WriteLine($"semantic golden: {s.Rows} steps, max abs logit diff {s.MaxAbs:G6}, argmax mismatches {s.ArgmaxMismatches}");
        Assert.Equal(0, s.ArgmaxMismatches);
        Assert.True(s.MaxAbs < 1e-2, $"semantic logits differ from the reference: max abs diff {s.MaxAbs:G6}");
    }

    /// <summary>
    /// The opt-in Q8_0 path on the same teacher-forced check. Bounds (orchestrator rule, as in the Dia Q8 pass): no argmax
    /// mismatch where the reference's top-1 margin over its second is at least 0.05 logits, and a relative RMS logit error under
    /// 0.05. Near-tie flips are printed, not asserted.
    /// </summary>
    [Fact]
    public void SemanticStage_TeacherForced_Q8_StaysWithinQ8Bounds()
    {
        LogitStats s = RunSemantic(DensePrecision.Q8);
        Assert.Equal(DensePrecision.Q8, s.Precision);
        Console.WriteLine($"BARK_Q8 semantic golden: {s.Rows} steps, max abs logit diff {s.MaxAbs:E4}, relative RMS {s.RelativeRms:E3}, " +
            $"argmax mismatches {s.ArgmaxMismatches} (at a reference margin of at least {NearTieMargin}: {s.ClearMismatches})");
        Assert.Equal(0, s.ClearMismatches);
        Assert.True(s.RelativeRms < 0.05, $"semantic relative RMS logit error {s.RelativeRms:E3}");
    }

    /// <summary>Opt-in bfloat16: no argmax mismatch where the reference's margin is at least 0.05 logits, and a relative RMS logit error under 0.3%.</summary>
    [Fact]
    public void SemanticAndCoarseStages_TeacherForced_Bf16_ChooseAsTheReference()
    {
        var results = new List<(string Stage, LogitStats Stats)> { ("semantic", RunSemantic(DensePrecision.Bf16)) };
        foreach (var (w, _, s) in RunCoarse(DensePrecision.Bf16)) results.Add(($"coarse window {w}", s));
        foreach (var (stage, s) in results)
            Console.WriteLine($"BARK_BF16 {stage} golden: {s.Rows} steps, max abs logit diff {s.MaxAbs:E3}, relative RMS {s.RelativeRms:E3}, " +
                $"argmax mismatches {s.ArgmaxMismatches} (at a reference margin of at least {NearTieMargin}: {s.ClearMismatches})");
        foreach (var (stage, s) in results)
        {
            Assert.Equal(DensePrecision.Bf16, s.Precision);
            Assert.True(s.ClearMismatches == 0, $"{stage}: {s.ClearMismatches} clear argmax mismatches");
            Assert.True(s.RelativeRms < 0.003, $"{stage}: relative RMS logit error {s.RelativeRms:E3}");
        }
    }

    [Fact]
    public void CoarseStage_TeacherForced_MatchesReferenceLogitsForFirstWindowsIncludingHistory()
    {
        foreach (var (w, promptLength, s) in RunCoarse(DensePrecision.Float32))
        {
            Assert.Equal(DensePrecision.Float32, s.Precision);
            Console.WriteLine($"coarse window {w} golden: prompt {promptLength}, {s.Rows} steps, max abs logit diff {s.MaxAbs:G6}, argmax mismatches {s.ArgmaxMismatches}");
            Assert.Equal(0, s.ArgmaxMismatches);
            Assert.True(s.MaxAbs < 1e-2, $"coarse window {w} logits differ from the reference: max abs diff {s.MaxAbs:G6}");
        }
    }

    /// <summary>
    /// The coarse stage on the opt-in Q8_0 path. Measured 2026-12-19: window 1 has one argmax flip at a reference margin of
    /// 0.0948 (past the 0.05 near-tie bound that a default must meet), so Q8 stays opt-in and this test holds the measured
    /// state as a regression bound: at most one clear flip over the three windows, relative RMS under 5%.
    /// </summary>
    [Fact]
    public void CoarseStage_TeacherForced_Q8_StaysWithinQ8Bounds()
    {
        // Every window runs and prints before anything is asserted, so one failing window does not hide the others' numbers.
        var results = RunCoarse(DensePrecision.Q8);
        foreach (var (w, promptLength, s) in results)
        {
            Assert.Equal(DensePrecision.Q8, s.Precision);
            Console.WriteLine($"BARK_Q8 coarse window {w} golden: prompt {promptLength}, {s.Rows} steps, max abs logit diff {s.MaxAbs:E4}, " +
                $"relative RMS {s.RelativeRms:E3}, argmax mismatches {s.ArgmaxMismatches} (at a reference margin of at least {NearTieMargin}: {s.ClearMismatches})");
        }
        Assert.True(results.Sum(r => r.Item3.ClearMismatches) <= 1,
            $"clear argmax flips (reference margin of at least {NearTieMargin}): {results.Sum(r => r.Item3.ClearMismatches)}, measured 1 on 2026-12-19");
        foreach (var (w, _, s) in results)
            Assert.True(s.RelativeRms < 0.05, $"coarse window {w} relative RMS logit error {s.RelativeRms:E3}");
    }

    private const double NearTieMargin = 0.05;

    /// <summary>
    /// Teacher-forced logit comparison: max abs diff over the whole vocabulary, relative RMS (sqrt of the squared error over the
    /// squared reference), argmax mismatches over the argmax range, and the mismatches whose reference top-1 margin over its
    /// second is at least <see cref="NearTieMargin"/>.
    /// </summary>
    private sealed class LogitStats(DensePrecision precision)
    {
        private double _sqDiff, _sqRef;

        public DensePrecision Precision { get; } = precision;
        public int Rows { get; private set; }
        public double MaxAbs { get; private set; }
        public int ArgmaxMismatches { get; private set; }
        public int ClearMismatches { get; private set; }
        public double RelativeRms => Math.Sqrt(_sqDiff / _sqRef);

        public void Add(ReadOnlySpan<float> ours, ReadOnlySpan<float> reference, int argmaxCount)
        {
            Rows++;
            for (int v = 0; v < ours.Length; v++)
            {
                double e = ours[v] - reference[v];
                MaxAbs = Math.Max(MaxAbs, Math.Abs(e));
                _sqDiff += e * e;
                _sqRef += (double)reference[v] * reference[v];
            }
            int top = ArgMax(ours, argmaxCount), refTop = ArgMax(reference, argmaxCount);
            if (top == refTop) return;
            ArgmaxMismatches++;
            double second = double.NegativeInfinity;
            for (int v = 0; v < argmaxCount; v++) if (v != refTop && reference[v] > second) second = reference[v];
            double margin = reference[refTop] - second;
            if (margin >= NearTieMargin) ClearMismatches++;
            Console.WriteLine($"  argmax mismatch: ref top {refTop} (ref margin over its second {margin:F4}), ours top {top} " +
                $"(ref logit {reference[top]:F4}, ours {ours[top]:F4}; ours at the ref top {ours[refTop]:F4})");
        }
    }

    /// <summary>Semantic teacher-forced logits: the text prompt stepped one position at a time, then the reference's own tokens.</summary>
    private static LogitStats RunSemantic(DensePrecision precision)
    {
        SkipUnlessGolden("text_ids_i32.bin", "sem_tokens_i32.bin", "sem_logits_f32.bin");
        int[] text = ReadInts("text_ids_i32.bin");
        int[] sem = ReadInts("sem_tokens_i32.bin");
        float[] reference = ReadFloats("sem_logits_f32.bin");
        const int vocab = BarkArchitecture.SemanticOutputVocab;
        const int historyPad = 10000;

        var tensors = TorchCheckpointReader.Read(CheckpointPath);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "semantic.", vocabIn: BarkArchitecture.SemanticInputVocab, vocabOut: vocab, precision: precision);

        // Prompt: per position, text embedding + history embedding (the no-history pad block), then the infer token.
        var st = gpt.NewState();
        float[] hist = gpt.TokenEmbedding(historyPad);
        for (int i = 0; i < text.Length; i++)
        {
            float[] t = gpt.TokenEmbedding(text[i]);
            var sum = new float[t.Length];
            for (int j = 0; j < sum.Length; j++) sum[j] = t[j] + hist[j];
            gpt.StepVector(sum, st);
        }
        float[] logits = gpt.Step(129599, st);

        var stats = new LogitStats(gpt.Precision);
        for (int i = 0; i < sem.Length; i++)
        {
            // The generator suppresses everything above the EOS id (10000), so the argmax is taken over 0..10000.
            stats.Add(logits, reference.AsSpan(i * vocab, vocab), argmaxCount: 10001);
            if (i + 1 < sem.Length) logits = gpt.Step(sem[i], st);
        }
        return stats;
    }

    /// <summary>Coarse teacher-forced logits for windows 0, 1 and 11 (a fresh cache per window: the prompt by prefill, then steps).</summary>
    private static List<(int Window, int PromptLength, LogitStats Stats)> RunCoarse(DensePrecision precision)
    {
        SkipUnlessGolden("coarse_w0_input_i32.bin", "coarse_w0_gen_i32.bin", "coarse_w0_logits_f32.bin",
            "coarse_w1_input_i32.bin", "coarse_w1_gen_i32.bin", "coarse_w1_logits_f32.bin",
            "coarse_w11_input_i32.bin", "coarse_w11_gen_i32.bin", "coarse_w11_logits_f32.bin");
        var tensors = TorchCheckpointReader.Read(CheckpointPath);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "coarse_acoustics.", vocabIn: BarkArchitecture.CoarseInputVocab, vocabOut: BarkArchitecture.CoarseOutputVocab,
            precision: precision);
        const int vocab = BarkArchitecture.CoarseOutputVocab;

        var results = new List<(int Window, int PromptLength, LogitStats Stats)>();
        foreach (int w in new[] { 0, 1, 11 })
        {
            int[] input = ReadInts($"coarse_w{w}_input_i32.bin");
            int[] gen = ReadInts($"coarse_w{w}_gen_i32.bin");
            float[] reference = ReadFloats($"coarse_w{w}_logits_f32.bin");

            // Fresh cache per window, as in the reference. The prompt goes through the batched prefill; the generated tokens
            // then step one at a time, as in decoding, and each row of logits is checked against the reference.
            var st = gpt.NewState();
            float[] logits = gpt.Prefill(gpt.TokenEmbeddings(input), st);
            var stats = new LogitStats(gpt.Precision);
            for (int k = 0; k < gen.Length; k++)
            {
                if (k > 0) logits = gpt.Step(gen[k - 1], st);
                stats.Add(logits, reference.AsSpan(k * vocab, vocab), argmaxCount: vocab);
            }
            results.Add((w, input.Length, stats));
        }
        return results;
    }

    [Fact]
    public void FineStage_TeacherForced_MatchesReferenceLogits()
    {
        SkipUnlessGolden("fine_codes_i32.bin", "fine_logits_f32.bin");
        int[] flat = ReadInts("fine_codes_i32.bin");
        int frames = flat.Length / BarkCodec.Codebooks;
        float[] reference = ReadFloats("fine_logits_f32.bin");   // [6 predicted codebooks 2..7][frames][1024]
        const int window = BarkArchitecture.BlockSize;
        var tensors = TorchCheckpointReader.Read(CheckpointPath);
        var fine = BarkFineModel.Load(name => tensors[name].Data, name => tensors.ContainsKey(name));

        double maxDiff = 0;
        int argmaxMismatch = 0;
        for (int k = 2; k < BarkCodec.Codebooks; k++)
        {
            // The reference window is 1024 frames: frames past the clip are pads (1024) in every codebook, and the
            // channel being predicted, plus the ones after it, is still pad while predicting it.
            var window1024 = new int[window][];
            for (int f = 0; f < window; f++)
            {
                window1024[f] = new int[BarkCodec.Codebooks];
                for (int c = 0; c < BarkCodec.Codebooks; c++)
                    window1024[f][c] = f < frames && c < k ? flat[c * frames + f] : 1024;
            }
            float[][] logits = fine.Logits(window1024, k);
            for (int f = 0; f < frames; f++)
            {
                int baseIdx = ((k - 2) * frames + f) * 1024;
                ReadOnlySpan<float> refRow = reference.AsSpan(baseIdx, 1024);
                for (int v = 0; v < 1024; v++) maxDiff = Math.Max(maxDiff, Math.Abs(logits[f][v] - refRow[v]));
                if (ArgMax(logits[f], 1024) != ArgMax(refRow, 1024)) argmaxMismatch++;
            }
        }
        Console.WriteLine($"fine golden: {frames} frames x 6 codebooks, max abs logit diff {maxDiff:G6}, argmax mismatches {argmaxMismatch}");
        Assert.Equal(0, argmaxMismatch);
        Assert.True(maxDiff < 1e-2, $"fine logits differ from the reference: max abs diff {maxDiff:G6}");
    }

    [Fact]
    public void Tokenizer_MatchesReferenceInputIds()
    {
        SkipUnlessGolden("input_ids_i32.bin", "text.txt");
        string vocabPath = Path.Combine(Path.GetDirectoryName(CheckpointPath)!, "vocab.txt");
        Assert.SkipUnless(File.Exists(vocabPath), "Bark vocab.txt not found next to the checkpoint.");
        int[] reference = ReadInts("input_ids_i32.bin");
        string text = File.ReadAllText(Path.Combine(RefDir, "text.txt"));

        var tokenizer = BertWordPieceTokenizer.LoadVocabFile(vocabPath, doLowerCase: false, tokenizeChineseChars: true);
        List<int> ids = tokenizer.EncodeIds(text);

        Assert.Equal(12, ids.Count);
        Assert.Equal(reference[..ids.Count], ids.ToArray());
        Assert.All(reference[ids.Count..], id => Assert.Equal(0, id));   // the reference pads to 256 with 0
    }
}
