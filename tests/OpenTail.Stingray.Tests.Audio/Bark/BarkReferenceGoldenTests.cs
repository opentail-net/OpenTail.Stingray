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

    internal static string CheckpointPath => Environment.GetEnvironmentVariable("STINGRAY_BARK_BIN") ?? @"F:\_models\bark-small\pytorch_model.bin";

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

    [Fact]
    public void SemanticStage_TeacherForced_MatchesReferenceLogits()
    {
        SkipUnlessGolden("text_ids_i32.bin", "sem_tokens_i32.bin", "sem_logits_f32.bin");
        int[] text = ReadInts("text_ids_i32.bin");
        int[] sem = ReadInts("sem_tokens_i32.bin");
        float[] reference = ReadFloats("sem_logits_f32.bin");
        const int vocab = BarkArchitecture.SemanticOutputVocab;
        const int historyPad = 10000;

        var tensors = TorchCheckpointReader.Read(CheckpointPath);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "semantic.", vocabIn: BarkArchitecture.SemanticInputVocab, vocabOut: vocab);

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

        double maxDiff = 0;
        int argmaxMismatch = 0;
        for (int i = 0; i < sem.Length; i++)
        {
            ReadOnlySpan<float> refRow = reference.AsSpan(i * vocab, vocab);
            for (int v = 0; v < vocab; v++) maxDiff = Math.Max(maxDiff, Math.Abs(logits[v] - refRow[v]));
            // The generator suppresses everything above the EOS id (10000), so the argmax is taken over 0..10000.
            if (ArgMax(logits, 10001) != ArgMax(refRow, 10001)) argmaxMismatch++;
            if (i + 1 < sem.Length) logits = gpt.Step(sem[i], st);
        }
        Console.WriteLine($"semantic golden: {sem.Length} steps, max abs logit diff {maxDiff:G6}, argmax mismatches {argmaxMismatch}");
        Assert.Equal(0, argmaxMismatch);
        Assert.True(maxDiff < 1e-2, $"semantic logits differ from the reference: max abs diff {maxDiff:G6}");
    }

    [Fact]
    public void CoarseStage_TeacherForced_MatchesReferenceLogitsForFirstWindowsIncludingHistory()
    {
        SkipUnlessGolden("coarse_w0_input_i32.bin", "coarse_w0_gen_i32.bin", "coarse_w0_logits_f32.bin",
            "coarse_w1_input_i32.bin", "coarse_w1_gen_i32.bin", "coarse_w1_logits_f32.bin",
            "coarse_w11_input_i32.bin", "coarse_w11_gen_i32.bin", "coarse_w11_logits_f32.bin");
        var tensors = TorchCheckpointReader.Read(CheckpointPath);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "coarse_acoustics.", vocabIn: BarkArchitecture.CoarseInputVocab, vocabOut: BarkArchitecture.CoarseOutputVocab);
        const int vocab = BarkArchitecture.CoarseOutputVocab;

        foreach (int w in new[] { 0, 1, 11 })
        {
            int[] input = ReadInts($"coarse_w{w}_input_i32.bin");
            int[] gen = ReadInts($"coarse_w{w}_gen_i32.bin");
            float[] reference = ReadFloats($"coarse_w{w}_logits_f32.bin");
            int l0 = input.Length;

            // Fresh cache per window, as in the reference. The prompt goes through the batched prefill; the generated tokens
            // then step one at a time, as in decoding, and each row of logits is checked against the reference.
            var st = gpt.NewState();
            float[] logits = gpt.Prefill(gpt.TokenEmbeddings(input), st);
            double maxDiff = 0;
            int argmaxMismatch = 0;
            for (int k = 0; k < gen.Length; k++)
            {
                if (k > 0) logits = gpt.Step(gen[k - 1], st);
                ReadOnlySpan<float> refRow = reference.AsSpan(k * vocab, vocab);
                for (int v = 0; v < vocab; v++) maxDiff = Math.Max(maxDiff, Math.Abs(logits[v] - refRow[v]));
                if (ArgMax(logits, vocab) != ArgMax(refRow, vocab)) argmaxMismatch++;
            }
            Console.WriteLine($"coarse window {w} golden: prompt {l0}, {gen.Length} steps, max abs logit diff {maxDiff:G6}, argmax mismatches {argmaxMismatch}");
            Assert.Equal(0, argmaxMismatch);
            Assert.True(maxDiff < 1e-2, $"coarse window {w} logits differ from the reference: max abs diff {maxDiff:G6}");
        }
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
