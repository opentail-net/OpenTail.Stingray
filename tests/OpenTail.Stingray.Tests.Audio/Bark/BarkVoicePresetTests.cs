using OpenTail.Stingray.Audio.Primitives;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Audio.Bark;

/// <summary>
/// Bark speaker presets (stage B7b, docs/3-product-and-runtime/2026-12-18-bark-tts-plan.md). The reader is checked on the real suno
/// preset v2/en_speaker_6 and on synthetic .npz files (no checkpoint needed). The goldens are the Hugging Face reference run with
/// that preset (golden\voice_en6, made by dump_voice_teacher_forced.py): each stage with its history, on the reference's own tokens,
/// with the helpers and tolerances of <see cref="BarkReferenceGoldenTests"/>. They skip visibly when the golden folder, the preset or
/// the checkpoint is absent.
/// </summary>
public sealed class BarkVoicePresetTests
{
    private const string VoiceDir = "voice_en6/";   // relative to the Bark golden folder
    private const string DefaultPreset = @"C:\Git-Public\example\bark-ref\bark\bark\assets\prompts\v2\en_speaker_6.npz";
    private const double Ratio = 75 / 49.9 * 2;      // coarse tokens per semantic token (the reference's semantic_to_coarse_ratio)
    private const int SemanticInfer = 129599;

    private static string PresetPath => Environment.GetEnvironmentVariable("STINGRAY_BARK_VOICE_NPZ") ?? DefaultPreset;

    private static void SkipUnlessVoiceGolden(params string[] files)
    {
        BarkReferenceGoldenTests.SkipUnlessGolden(files.Select(f => VoiceDir + f).ToArray());
        Assert.SkipUnless(File.Exists(PresetPath), "Bark preset v2/en_speaker_6.npz not found (set STINGRAY_BARK_VOICE_NPZ).");
    }

    [Fact]
    public void Load_RealPreset_HasTheArrayLengthsTheReferenceReports()
    {
        SkipUnlessVoiceGolden("meta_i32.bin");
        int[] meta = BarkReferenceGoldenTests.ReadInts(VoiceDir + "meta_i32.bin");

        BarkVoicePreset preset = BarkVoicePreset.Load(PresetPath);

        Console.WriteLine($"voice preset: semantic {preset.Semantic.Length}, coarse 2 x {preset.Coarse[0].Length}, fine 8 x {preset.Fine[0].Length}");
        Assert.Equal(meta[0], preset.Semantic.Length);
        Assert.Equal(2, preset.Coarse.Length);
        Assert.Equal(meta[1], preset.Coarse[0].Length);
        Assert.Equal(8, preset.Fine.Length);
        Assert.Equal(meta[2], preset.Fine[0].Length);
        Assert.All(preset.Semantic, v => Assert.InRange(v, 0, 9999));
        Assert.All(preset.Coarse, row => Assert.All(row, v => Assert.InRange(v, 0, 1023)));
        Assert.All(preset.Fine, row => Assert.All(row, v => Assert.InRange(v, 0, 1023)));
    }

    [Fact]
    public void Stages_WithVoice_ProduceTheReferenceShapesAndCodeRanges()
    {
        SkipUnlessVoiceGolden("meta_i32.bin", "sem_tokens_i32.bin");
        string dir = Path.GetDirectoryName(BarkReferenceGoldenTests.CheckpointPath)!;
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "vocab.txt")), "Bark vocab.txt not found next to the checkpoint.");
        int[] meta = BarkReferenceGoldenTests.ReadInts(VoiceDir + "meta_i32.bin");
        int[] sem = BarkReferenceGoldenTests.ReadInts(VoiceDir + "sem_tokens_i32.bin");
        var voice = BarkVoicePreset.Load(PresetPath);

        // The stages run with the reference's own semantic tokens. Sampling differs from torch, so only shapes, ranges and the
        // deterministic parts (codebook alternation, the codes of the first two codebooks) are checked, not the sampled values.
        var pipeline = BarkPipeline.Load(dir);
        var rng = new Random(0);
        int[] coarse = pipeline.GenerateCoarse(sem, rng, voice);
        Assert.Equal(meta[4], coarse.Length);
        for (int j = 0; j < coarse.Length; j++)
        {
            if (j % 2 == 0) Assert.InRange(coarse[j], 10000, 11023);   // codebook 0
            else Assert.InRange(coarse[j], 11024, 12095);              // codebook 1
        }

        int[][] fine = pipeline.GenerateFine(coarse, rng, voice);
        Assert.Equal(8, fine.Length);
        Assert.All(fine, codebook => Assert.Equal(meta[5], codebook.Length));
        for (int f = 0; f < meta[5]; f++)
        {
            Assert.Equal((coarse[2 * f] - 10000) % 1024, fine[0][f]);
            Assert.Equal((coarse[2 * f + 1] - 10000) % 1024, fine[1][f]);
        }
        Assert.All(fine, codebook => Assert.All(codebook, v => Assert.InRange(v, 0, 1023)));
    }

    [Fact]
    public void Synthetic_Presets_ReadInt64AndInt32_AndRejectWhatTheReferenceRejects()
    {
        string dir = NewTempDir();
        try
        {
            string ok = Path.Combine(dir, "ok.npz");
            WriteNpz(ok,
                ("semantic_prompt", Npy("<i8", "False", [3], [5, 9999, 0])),
                ("coarse_prompt", Npy("<i4", "False", [2, 2], [1, 2, 3, 1023])),
                ("fine_prompt", Npy("<i8", "False", [8, 2], Enumerable.Range(0, 16).Select(i => (long)i).ToArray())));
            BarkVoicePreset preset = BarkVoicePreset.Load(ok);
            Assert.Equal(new[] { 5, 9999, 0 }, preset.Semantic);
            Assert.Equal(new[] { new[] { 1, 2 }, new[] { 3, 1023 } }, preset.Coarse);
            Assert.Equal(new[] { 6, 7 }, preset.Fine[3]);

            // Semantic ids 0..9999, codes 0..1023, two coarse rows, eight fine rows, C order, no Fortran order, int64 or int32.
            ArgumentException Rejected(string file, params (string Name, byte[] Npy)[] members) =>
                Assert.Throws<ArgumentException>(() => { WriteNpz(Path.Combine(dir, file), members); BarkVoicePreset.Load(Path.Combine(dir, file)); });
            byte[] semantic = Npy("<i8", "False", [2], [1, 2]);
            byte[] coarse = Npy("<i8", "False", [2, 1], [1, 2]);
            byte[] fine = Npy("<i8", "False", [8, 1], [1, 2, 3, 4, 5, 6, 7, 8]);
            Rejected("semantic-10000.npz", ("semantic_prompt", Npy("<i8", "False", [2], [1, 10000])), ("coarse_prompt", coarse), ("fine_prompt", fine));
            Rejected("coarse-1024.npz", ("semantic_prompt", semantic), ("coarse_prompt", Npy("<i8", "False", [2, 1], [1, 1024])), ("fine_prompt", fine));
            Rejected("coarse-3rows.npz", ("semantic_prompt", semantic), ("coarse_prompt", Npy("<i8", "False", [3, 1], [1, 2, 3])), ("fine_prompt", fine));
            Rejected("fine-7rows.npz", ("semantic_prompt", semantic), ("coarse_prompt", coarse), ("fine_prompt", Npy("<i8", "False", [7, 1], [1, 2, 3, 4, 5, 6, 7])));
            Rejected("semantic-2d.npz", ("semantic_prompt", Npy("<i8", "False", [1, 2], [1, 2])), ("coarse_prompt", coarse), ("fine_prompt", fine));
            // Fortran (column-major) order, as suno's coarse_prompt is stored: flat [1,2,3,4] of shape [2,2] is the logical rows [1,3] and [2,4].
            string column = Path.Combine(dir, "fortran.npz");
            WriteNpz(column, ("semantic_prompt", semantic), ("coarse_prompt", Npy("<i8", "True", [2, 2], [1, 2, 3, 4])), ("fine_prompt", fine));
            Assert.Equal(new[] { new[] { 1, 3 }, new[] { 2, 4 } }, BarkVoicePreset.Load(column).Coarse);
            Assert.Throws<InvalidDataException>(() =>
            {
                WriteNpz(Path.Combine(dir, "float.npz"), ("semantic_prompt", Npy("<f8", "False", [2], [1, 2])), ("coarse_prompt", coarse), ("fine_prompt", fine));
                BarkVoicePreset.Load(Path.Combine(dir, "float.npz"));
            });
            Assert.Throws<InvalidDataException>(() =>
            {
                WriteNpz(Path.Combine(dir, "no-fine.npz"), ("semantic_prompt", semantic), ("coarse_prompt", coarse));
                BarkVoicePreset.Load(Path.Combine(dir, "no-fine.npz"));
            });
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>The checkpoint's speaker_embeddings folder, as Hugging Face keeps it: three files for a speaker.</summary>
    [Fact]
    public void Choose_TakesTheNamedSpeakerOrTheDefaultOne()
    {
        string dir = NewTempDir();
        try
        {
            Assert.Null(BarkVoicePreset.Choose(null, dir));                 // none installed: the model makes one up
            Assert.Contains("speaker_embeddings", Assert.Throws<ArgumentException>(() => BarkVoicePreset.Choose("v2/voice", dir)).Message);

            Directory.CreateDirectory(Path.Combine(dir, "v2"));
            Speaker(BarkVoicePreset.DefaultSpeaker, 5);
            Speaker("v2/voice", 7);
            foreach (string? none in new[] { null, " ", "af_heart" }) Assert.Equal([5], BarkVoicePreset.Choose(none, dir)!.Semantic);
            foreach (string name in new[] { "v2/voice", "voice", "voice.npz" }) Assert.Equal([7], BarkVoicePreset.Choose(name, dir)!.Semantic);
            Assert.Equal([2], BarkVoicePreset.Choose("voice", dir)!.Coarse[1]);
            Assert.Null(BarkVoicePreset.Choose("random", dir));
            Assert.Contains($"{BarkVoicePreset.DefaultSpeaker}, v2/voice", Assert.Throws<ArgumentException>(() => BarkVoicePreset.Choose("missing", dir)).Message);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }

        void Speaker(string name, int semantic)
        {
            string at = Path.Combine(dir, name);
            File.WriteAllBytes(at + "_semantic_prompt.npy", Npy("<i8", "False", [1], [semantic]));
            File.WriteAllBytes(at + "_coarse_prompt.npy", Npy("<i8", "False", [2, 1], [1, 2]));
            File.WriteAllBytes(at + "_fine_prompt.npy", Npy("<i8", "False", [8, 1], [1, 2, 3, 4, 5, 6, 7, 8]));
        }
    }

    [Fact]
    public void SemanticStage_Voice_TeacherForced_MatchesReferenceLogits()
    {
        SkipUnlessVoiceGolden("text_ids_i32.bin", "sem_tokens_i32.bin", "sem_logits_f32.bin");
        int[] text = BarkReferenceGoldenTests.ReadInts(VoiceDir + "text_ids_i32.bin");
        int[] sem = BarkReferenceGoldenTests.ReadInts(VoiceDir + "sem_tokens_i32.bin");
        float[] reference = BarkReferenceGoldenTests.ReadFloats(VoiceDir + "sem_logits_f32.bin");
        const int vocab = BarkArchitecture.SemanticOutputVocab;
        int[] history = BarkPipeline.SemanticHistoryTokens(BarkVoicePreset.Load(PresetPath));

        var tensors = TorchCheckpointReader.Read(BarkReferenceGoldenTests.CheckpointPath);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "semantic.", vocabIn: BarkArchitecture.SemanticInputVocab, vocabOut: vocab, precision: DensePrecision.Float32);

        var st = gpt.NewState();
        float[] logits = PrimeSemantic(gpt, st, text, history);
        double maxDiff = 0;
        int argmaxMismatch = 0;
        for (int i = 0; i < sem.Length; i++)
        {
            ReadOnlySpan<float> refRow = reference.AsSpan(i * vocab, vocab);
            for (int v = 0; v < vocab; v++) maxDiff = Math.Max(maxDiff, Math.Abs(logits[v] - refRow[v]));
            if (BarkReferenceGoldenTests.ArgMax(logits, 10001) != BarkReferenceGoldenTests.ArgMax(refRow, 10001)) argmaxMismatch++;
            if (i + 1 < sem.Length) logits = gpt.Step(sem[i], st);
        }

        // Control, printed not asserted: the same first logits with the unprompted (pad) history. The gap shows how much the
        // voice changes the stage, so a golden that the history could not move would be visible here.
        var controlState = gpt.NewState();
        float[] control = PrimeSemantic(gpt, controlState, text, Enumerable.Repeat(10000, history.Length).ToArray());
        ReadOnlySpan<float> firstRef = reference.AsSpan(0, vocab);
        double controlDiff = 0;
        for (int v = 0; v < vocab; v++) controlDiff = Math.Max(controlDiff, Math.Abs(control[v] - firstRef[v]));

        Console.WriteLine($"semantic voice golden: {sem.Length} steps, max abs logit diff {maxDiff:G6}, argmax mismatches {argmaxMismatch}; "
            + $"unprompted control on the first step differs by {controlDiff:G6}");
        Assert.Equal(0, argmaxMismatch);
        Assert.True(maxDiff < 1e-2, $"semantic logits with the voice differ from the reference: max abs diff {maxDiff:G6}");
    }

    /// <summary>
    /// The semantic prompt, one step per position (the text embedding plus the history embedding, as BarkSemanticModel sums them),
    /// then the infer token. Returns the logits after the infer token; <paramref name="st"/> holds the cache.
    /// </summary>
    private static float[] PrimeSemantic(BarkCausalGpt gpt, BarkCausalGpt.State st, int[] text, int[] history)
    {
        for (int i = 0; i < text.Length; i++)
        {
            float[] sum = gpt.TokenEmbedding(text[i]);
            float[] h = gpt.TokenEmbedding(history[i]);
            for (int j = 0; j < sum.Length; j++) sum[j] += h[j];
            gpt.StepVector(sum, st);
        }
        return gpt.Step(SemanticInfer, st);
    }

    [Fact]
    public void CoarseStage_Voice_PromptsAndLogitsMatchReference_ForWindowsWithHistory()
    {
        SkipUnlessVoiceGolden("meta_i32.bin", "sem_tokens_i32.bin", "coarse_tokens_i32.bin");
        int[] meta = BarkReferenceGoldenTests.ReadInts(VoiceDir + "meta_i32.bin");
        int last = meta[7];
        SkipUnlessVoiceGolden(
            "coarse_w0_input_i32.bin", "coarse_w0_gen_i32.bin", "coarse_w0_logits_f32.bin",
            "coarse_w1_input_i32.bin", "coarse_w1_gen_i32.bin", "coarse_w1_logits_f32.bin",
            $"coarse_w{last}_input_i32.bin", $"coarse_w{last}_gen_i32.bin", $"coarse_w{last}_logits_f32.bin");

        // The window prompts (history included) must equal the reference's exactly: this checks the history arithmetic.
        var voice = BarkVoicePreset.Load(PresetPath);
        int[] sem = BarkReferenceGoldenTests.ReadInts(VoiceDir + "sem_tokens_i32.bin");
        int[] coarseTokens = BarkReferenceGoldenTests.ReadInts(VoiceDir + "coarse_tokens_i32.bin");
        var (histSemantic, histCoarse) = BarkPipeline.CoarseHistoryTokens(voice);
        int[] semanticAll = [.. histSemantic, .. BarkPipeline.MaskSemanticPad(sem)];

        var tensors = TorchCheckpointReader.Read(BarkReferenceGoldenTests.CheckpointPath);
        var gpt = BarkCausalGpt.Load(name => tensors[name].Data, name => tensors.ContainsKey(name),
            prefix: "coarse_acoustics.", vocabIn: BarkArchitecture.CoarseInputVocab, vocabOut: BarkArchitecture.CoarseOutputVocab, precision: DensePrecision.Float32);
        const int vocab = BarkArchitecture.CoarseOutputVocab;

        foreach (int w in new[] { 0, 1, last })
        {
            int[] input = BarkReferenceGoldenTests.ReadInts(VoiceDir + $"coarse_w{w}_input_i32.bin");
            int[] gen = BarkReferenceGoldenTests.ReadInts(VoiceDir + $"coarse_w{w}_gen_i32.bin");
            float[] reference = BarkReferenceGoldenTests.ReadFloats(VoiceDir + $"coarse_w{w}_logits_f32.bin");

            int total = 60 * w;   // every window before this one generated a full 60 tokens
            var soFar = new List<int>(histCoarse);
            soFar.AddRange(coarseTokens.Take(total));
            int semanticIdx = histSemantic.Length + (int)Math.Round(total / Ratio, MidpointRounding.ToEven);
            Assert.Equal(input, BarkPipeline.CoarseWindowPrompt(semanticAll, semanticIdx, soFar));

            // Teacher-forced logits on the reference's prompt, as in BarkReferenceGoldenTests.
            var st = gpt.NewState();
            float[] logits = gpt.Prefill(gpt.TokenEmbeddings(input), st);
            double maxDiff = 0;
            int argmaxMismatch = 0;
            for (int k = 0; k < gen.Length; k++)
            {
                if (k > 0) logits = gpt.Step(gen[k - 1], st);
                ReadOnlySpan<float> refRow = reference.AsSpan(k * vocab, vocab);
                for (int v = 0; v < vocab; v++) maxDiff = Math.Max(maxDiff, Math.Abs(logits[v] - refRow[v]));
                if (BarkReferenceGoldenTests.ArgMax(logits, vocab) != BarkReferenceGoldenTests.ArgMax(refRow, vocab)) argmaxMismatch++;
            }
            Console.WriteLine($"coarse voice window {w} golden: prompt {input.Length}, {gen.Length} steps, max abs logit diff {maxDiff:G6}, argmax mismatches {argmaxMismatch}");
            Assert.Equal(0, argmaxMismatch);
            Assert.True(maxDiff < 1e-2, $"coarse window {w} logits with the voice differ from the reference: max abs diff {maxDiff:G6}");
        }
    }

    [Fact]
    public void FineStage_Voice_TeacherForced_MatchesReferenceLogits()
    {
        SkipUnlessVoiceGolden("fine_codes_i32.bin", "fine_hist_logits_f32.bin", "coarse_tokens_i32.bin");
        int[] flat = BarkReferenceGoldenTests.ReadInts(VoiceDir + "fine_codes_i32.bin");
        int frames = flat.Length / BarkCodec.Codebooks;
        int[] coarse = BarkReferenceGoldenTests.ReadInts(VoiceDir + "coarse_tokens_i32.bin");
        float[] reference = BarkReferenceGoldenTests.ReadFloats(VoiceDir + "fine_hist_logits_f32.bin");   // [6][frames][1024]
        const int vocab = 1024;

        // The production input (history rows, coarse rows, pad rows) must be one window for this clip, as in the reference run.
        int[][] input = BarkPipeline.FineInputFrames(BarkVoicePreset.Load(PresetPath), coarse, out int history);
        Assert.Equal(BarkArchitecture.BlockSize, input.Length);
        Assert.Equal(frames, coarse.Length / 2);

        var tensors = TorchCheckpointReader.Read(BarkReferenceGoldenTests.CheckpointPath);
        var fine = BarkFineModel.Load(name => tensors[name].Data, name => tensors.ContainsKey(name));

        double maxDiff = 0;
        int argmaxMismatch = 0;
        for (int k = 2; k < BarkCodec.Codebooks; k++)
        {
            // Teacher forcing for codebook k: codebooks 2..k-1 of the new frames are the reference's final codes; codebooks k.. stay pad.
            var window = new int[BarkArchitecture.BlockSize][];
            for (int r = 0; r < window.Length; r++) window[r] = (int[])input[r].Clone();
            for (int f = 0; f < frames; f++)
                for (int c = 2; c < k; c++)
                    window[history + f][c] = flat[c * frames + f];
            float[][] logits = fine.Logits(window, k);
            for (int f = 0; f < frames; f++)
            {
                int baseIdx = ((k - 2) * frames + f) * vocab;
                ReadOnlySpan<float> refRow = reference.AsSpan(baseIdx, vocab);
                for (int v = 0; v < vocab; v++) maxDiff = Math.Max(maxDiff, Math.Abs(logits[history + f][v] - refRow[v]));
                if (BarkReferenceGoldenTests.ArgMax(logits[history + f], vocab) != BarkReferenceGoldenTests.ArgMax(refRow, vocab)) argmaxMismatch++;
            }
        }
        Console.WriteLine($"fine voice golden: {frames} frames, {history} history rows, 6 codebooks, max abs logit diff {maxDiff:G6}, argmax mismatches {argmaxMismatch}");
        Assert.Equal(0, argmaxMismatch);
        Assert.True(maxDiff < 1e-2, $"fine logits with the voice differ from the reference: max abs diff {maxDiff:G6}");
    }

    /// <summary>Voices arrive over HTTP: only names inside the presets folder resolve; paths and traversal are refused.</summary>
    [Fact]
    public void Resolve_OnlyReadsInsideThePresetsFolder()
    {
        string dir = NewTempDir();
        try
        {
            Directory.CreateDirectory(Path.Combine(dir, "v2"));
            byte[] semantic = Npy("<i8", "False", [1], [7]);
            byte[] coarse = Npy("<i8", "False", [2, 1], [1, 2]);
            byte[] fine = Npy("<i8", "False", [8, 1], [1, 2, 3, 4, 5, 6, 7, 8]);
            WriteNpz(Path.Combine(dir, "v2", "voice.npz"), ("semantic_prompt", semantic), ("coarse_prompt", coarse), ("fine_prompt", fine));

            Assert.Equal(new[] { 7 }, BarkVoicePreset.Resolve("v2/voice", dir)!.Semantic);
            Assert.Equal(new[] { 7 }, BarkVoicePreset.Resolve("v2/voice.npz", dir)!.Semantic);
            foreach (string? missing in new[] { null, "  ", "af_heart", "v2/missing" }) Assert.Null(BarkVoicePreset.Resolve(missing, dir));
            Assert.Null(BarkVoicePreset.Resolve("v2/voice", null));

            string absolute = Path.Combine(dir, "v2", "voice.npz");
            Assert.Throws<ArgumentException>(() => BarkVoicePreset.Resolve(absolute, dir));
            Assert.Throws<ArgumentException>(() => BarkVoicePreset.Resolve(absolute, null));
            Assert.Throws<ArgumentException>(() => BarkVoicePreset.Resolve("../outside", Path.Combine(dir, "v2")));
            Assert.Throws<ArgumentException>(() => BarkVoicePreset.Resolve("v2\\..\\..\\x", dir));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static string NewTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "stingray-bark-voice-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void WriteNpz(string path, params (string Name, byte[] Npy)[] members)
    {
        using ZipArchive zip = ZipFile.Open(path, ZipArchiveMode.Create);
        foreach (var (name, npy) in members)
        {
            using Stream stream = zip.CreateEntry(name + ".npy").Open();
            stream.Write(npy);
        }
    }

    /// <summary>A version 1.0 .npy member, header padded to 64 bytes as NumPy writes it.</summary>
    private static byte[] Npy(string descr, string fortranOrder, int[] shape, long[] values)
    {
        string shapeText = shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(", ", shape) + ")";
        string dict = $"{{'descr': '{descr}', 'fortran_order': {fortranOrder}, 'shape': {shapeText}, }}";
        int pad = (64 - (10 + dict.Length + 1) % 64) % 64;
        string header = dict + new string(' ', pad) + "\n";
        int elementSize = descr == "<i8" ? 8 : 4;
        var bytes = new byte[10 + header.Length + values.Length * elementSize];
        byte[] magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0];
        magic.CopyTo(bytes, 0);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(8), (ushort)header.Length);
        Encoding.Latin1.GetBytes(header, 0, header.Length, bytes, 10);
        int at = 10 + header.Length;
        foreach (long v in values)
        {
            if (elementSize == 8) BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(at), v);
            else BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(at), (int)v);
            at += elementSize;
        }
        return bytes;
    }
}
