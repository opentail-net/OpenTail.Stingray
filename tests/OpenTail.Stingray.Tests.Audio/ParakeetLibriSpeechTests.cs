namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Parakeet CTC 0.6B on the 4 audio.cpp LibriSpeech validation clips (ground truth next to each wav), per checkpoint
/// quantization (cstr/parakeet-ctc-0.6b-GGUF: q4_k and the unquantized file), to separate model-code errors from
/// quantization errors. Word error rate by edit distance.
/// </summary>
public sealed class ParakeetLibriSpeechTests
{
    private static string? Find(string rel) =>
        OpenTail.Stingray.Tests.Audio.AudioTestPaths.FindRepoPathOrModel(rel);

    private static int WordEdits(string[] a, string[] b)
    {
        var d = new int[a.Length + 1, b.Length + 1];
        for (int i = 0; i <= a.Length; i++) d[i, 0] = i;
        for (int j = 0; j <= b.Length; j++) d[0, j] = j;
        for (int i = 1; i <= a.Length; i++)
            for (int j = 1; j <= b.Length; j++)
                d[i, j] = Math.Min(Math.Min(d[i - 1, j] + 1, d[i, j - 1] + 1), d[i - 1, j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
        return d[a.Length, b.Length];
    }

    private static string[] Words(string s) =>
        new string(s.ToUpperInvariant().Where(c => char.IsLetterOrDigit(c) || c == '\'' || char.IsWhiteSpace(c)).ToArray())
            .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

    // CrispASR (the reference implementation for these GGUFs, examples/CrispASR, built 2026-09-25) on the unquantized
    // checkpoint, casing and punctuation stripped. Before the tokenizer fix we dropped "a" (id 3) in 0001 twice.
    private static readonly Dictionary<string, string> s_crispAsr = new()
    {
        ["librispeech_test_clean_6930-75918-0000"] = "concord returned to its place amidst the tents",
        ["librispeech_test_clean_6930-75918-0001"] = "the english forwarded to the french baskets of flowers of which they had made a plentiful provision to greet the arrival of the young princess the french in return invited the english to a supper which was to be given the next day",
        ["librispeech_test_other_7902-96591-0000"] = "i'm from the cutter lying off the coast",
        ["librispeech_test_other_7902-96591-0001"] = "don't cry he said i was obliged to come",
    };

    /// <summary>NVIDIA's Conformer-CTC Small from its own .nemo file: half the front end, other weight names. audio.cpp 4b3ff2cc writes the same four texts, its mistake in the third included (2027-01-01).</summary>
    [Fact]
    public void ConformerCtc_FromNvidiasOwnFile_WritesWhatAudioCppWrites()
    {
        string? model = AudioTestPaths.FindModelFile("stt_en_conformer_ctc_small.nemo"), clips = Find("examples/audio.cpp/assets/asr_validation/librispeech");
        Assert.SkipUnless(model != null && clips != null, "stt_en_conformer_ctc_small.nemo or the LibriSpeech clips not found");
        using var pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(model!);
        foreach (var (clip, text) in s_crispAsr)
        {
            var (samples, rate, _) = WavReader.ReadWav(Path.Combine(clips!, clip + ".wav"));
            var heard = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = rate });
            Assert.Equal(text.Replace("i'm from", "i from"), heard.Text);
            Assert.InRange(heard.Segments[^1].End.TotalSeconds, samples.Length / (double)rate * 0.7, samples.Length / (double)rate + 0.1); // a step is 40 ms here, not 80
        }
    }

    /// <summary>Phonon-2, whose 8-bit weights stay in 8 bits. CrispASR 0.8.29 writes the same four texts (2027-01-01).</summary>
    [Fact]
    public void Phonon2_WritesWhatIsSaid_AndReadsTheExpectedWords()
    {
        string? model = AudioTestPaths.FindModelFile("phonon2-q8_0.gguf"), clips = Find("examples/audio.cpp/assets/asr_validation/librispeech");
        Assert.SkipUnless(model != null && clips != null, "phonon2-q8_0.gguf or the LibriSpeech clips not found");
        using var pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(model!);
        string hear(string clip, params string[] expected)
        {
            var (samples, rate, _) = WavReader.ReadWav(Path.Combine(clips!, clip + ".wav"));
            return string.Join(' ', Words(pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = rate, ExpectedWords = expected }).Text)).ToLowerInvariant();
        }
        foreach (var (clip, text) in s_crispAsr) Assert.Equal(text, hear(clip));
        Assert.Equal("don't cry he said i was obliged to come", hear("librispeech_test_other_7902-96591-0001", "Tintoret", "merganser", "Hollan")); // names that are not there change nothing
    }

    [Theory]
    [InlineData("parakeet-ctc-0.6b-q4_k.gguf", 0.06)]
    [InlineData("parakeet-ctc-0.6b-f16.gguf", 0.06)]
    public void LibriSpeech_WordErrorRate(string file, double maxWer)
    {
        string? model = Find($"models/_models/{file}") ?? Find($"models/{file}");
        string? clipDir = Find("examples/audio.cpp/assets/asr_validation/librispeech");
        Assert.SkipUnless(model != null && clipDir != null, $"{file} or the LibriSpeech clips not found");

        using var pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(model!);
        int edits = 0, words = 0;
        foreach (var wav in Directory.GetFiles(clipDir!, "*.wav").Order())
        {
            var (samples, sr, _) = WavReader.ReadWav(wav);
            if (sr != 16000) samples = AudioResampler.Resample(samples, sr, 16000);
            var result = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = 16000, Language = "en", Task = SpeechTask.Transcribe });
            var truth = Words(File.ReadAllText(Path.ChangeExtension(wav, ".txt")));
            int e = WordEdits(truth, Words(result.Text));
            edits += e;
            words += truth.Length;
            Console.WriteLine($"[Parakeet {file}] {Path.GetFileNameWithoutExtension(wav)}: {e}/{truth.Length} edits\n  ours: {result.Text}");
            string expected = s_crispAsr[Path.GetFileNameWithoutExtension(wav)];
            if (file.Contains("q4_k")) expected = expected.Replace("cutter", "kutter"); // CrispASR writes this too on the q4_k file (2026-12-22)
            Assert.Equal(string.Join(' ', Words(expected)), string.Join(' ', Words(result.Text)));
        }
        double wer = (double)edits / words;
        Console.WriteLine($"[Parakeet {file}] WER {wer:P1} ({edits}/{words})");
        Assert.True(wer <= maxWer, $"WER {wer:P1}");
    }

    // CrispASR 2026-09-27, `crispasr -m parakeet-tdt-0.6b-v2-q4_k.gguf -f <clip> --gpu-backend cpu -nt`: the same GGUF,
    // so the text (casing and punctuation included) must match exactly.
    private static readonly Dictionary<string, string> s_crispAsrTdt = new()
    {
        ["librispeech_test_clean_6930-75918-0000"] = "Concord returned to its place amidst the tents.",
        ["librispeech_test_clean_6930-75918-0001"] = "The English forwarded to the French baskets of flowers, of which they had made a plentiful provision to greet the arrival of the young princess. The French, in return, invited the English to a supper, which was to be given the next day.",
        ["librispeech_test_other_7902-96591-0000"] = "I am from the cutter lying off the coast.",
        ["librispeech_test_other_7902-96591-0001"] = "Don't cry, he said. I was obliged to come.",
    };

    /// <summary>
    /// Parakeet TDT 0.6B v3 leaves <c>parakeet.xscaling</c> out of its file and needs the encoder input scaled. The words, without casing and
    /// punctuation: on the q4_k file CrispASR and this engine differ in a comma or a trailing word now and then, never in the words below.
    /// </summary>
    [Fact]
    public void Tdt06bV3_LibriSpeech_Words()
    {
        const string file = "parakeet-tdt-0.6b-v3-q4_k.gguf";
        string? model = Find($"models/_models/parakeet-tdt-0.6b-v3/{file}") ?? Find($"models/_models/{file}") ?? Find($"models/{file}");
        string? clipDir = Find("examples/audio.cpp/assets/asr_validation/librispeech");
        Assert.SkipUnless(model != null && clipDir != null, $"{file} or the LibriSpeech clips not found");

        using var pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(model!);
        foreach (var wav in Directory.GetFiles(clipDir!, "*.wav").Order())
        {
            var (samples, sr, _) = WavReader.ReadWav(wav);
            var result = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = sr, Task = SpeechTask.Transcribe });
            Console.WriteLine($"[Parakeet v3] {Path.GetFileNameWithoutExtension(wav)}: {result.Text}");
            Assert.Equal(string.Join(' ', Words(s_crispAsr[Path.GetFileNameWithoutExtension(wav)])), string.Join(' ', Words(result.Text)));
        }
    }

    /// <summary>
    /// About two minutes made of the four clips, 0.3 s apart. Read in one piece, v3 loses whole stretches of it; cut into pieces
    /// (<c>ParakeetSplitter</c>) it must give every clip's words, once each, with the word times on the recording's own clock.
    /// </summary>
    [Fact]
    public void Tdt06bV3_LongRecording_NoWordsLostOrDoubled()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_HEAVY_TESTS") == "1", "Set STINGRAY_RUN_HEAVY_TESTS=1.");
        const string file = "parakeet-tdt-0.6b-v3-q4_k.gguf";
        string? model = Find($"models/_models/parakeet-tdt-0.6b-v3/{file}") ?? Find($"models/_models/{file}") ?? Find($"models/{file}");
        string? clipDir = Find("examples/audio.cpp/assets/asr_validation/librispeech");
        Assert.SkipUnless(model != null && clipDir != null, $"{file} or the LibriSpeech clips not found");

        var audio = new List<float>();
        var expected = new List<string>();
        string[] wavs = [.. Directory.GetFiles(clipDir!, "*.wav").Order()];
        for (int i = 0; audio.Count < 120 * 16000; i++)
        {
            string wav = wavs[i % wavs.Length];
            var (samples, sr, _) = WavReader.ReadWav(wav);
            Assert.Equal(16000, sr);
            audio.AddRange(samples);
            audio.AddRange(new float[4800]);
            expected.AddRange(Words(s_crispAsr[Path.GetFileNameWithoutExtension(wav)]));
        }

        var progress = new List<(int Done, int Total)>();
        using var pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(model!);
        var result = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = [.. audio], Progress = (d, t) => progress.Add((d, t)) });

        string[] heard = Words(result.Text);
        int edits = WordEdits([.. expected], heard);
        Console.WriteLine($"[Parakeet v3 long] {audio.Count / 16000.0:F1} s, {progress.Count} pieces, {edits}/{expected.Count} edits");
        // A clip that starts a piece is heard with the small differences CrispASR also shows ("plentable"); a lost clip is 8 words or more.
        Assert.True(edits <= expected.Count / 100, $"{edits}/{expected.Count} edits:\n{result.Text}");

        Assert.True(progress.Count > 1);
        Assert.Equal((progress.Count, progress.Count), progress[^1]);
        Assert.Equal(result.Segments.Select((_, i) => i), result.Segments.Select(s => s.Id));
        for (int i = 1; i < result.Segments.Count; i++)
            Assert.True(result.Segments[i].Start >= result.Segments[i - 1].Start, $"word {i} goes back in time");
        Assert.InRange(result.Segments[^1].End.TotalSeconds, audio.Count / 16000.0 - 2, audio.Count / 16000.0);

        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() =>
            pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = [.. audio], Cancellation = cancelled.Token }));
    }

    /// <summary>Parakeet TDT 0.6B v2 (no CTC head): greedy TDT decoding, docs/103 item 14.</summary>
    [Fact]
    public void Tdt06bV2_LibriSpeech_MatchesCrispAsr()
    {
        const string file = "parakeet-tdt-0.6b-v2-q4_k.gguf";
        string? model = Find($"models/_models/parakeet-tdt-0.6b-v2/{file}") ?? Find($"models/_models/{file}") ?? Find($"models/{file}");
        string? clipDir = Find("examples/audio.cpp/assets/asr_validation/librispeech");
        Assert.SkipUnless(model != null && clipDir != null, $"{file} or the LibriSpeech clips not found");

        using var pipeline = OpenTail.Stingray.Audio.Parakeet.ParakeetPipeline.Load(model!);
        foreach (var wav in Directory.GetFiles(clipDir!, "*.wav").Order())
        {
            var (samples, sr, _) = WavReader.ReadWav(wav);
            if (sr != 16000) samples = AudioResampler.Resample(samples, sr, 16000);
            var result = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = samples, SampleRate = 16000, Language = "en", Task = SpeechTask.Transcribe });
            Console.WriteLine($"[Parakeet TDT] {Path.GetFileNameWithoutExtension(wav)}: {result.Text}");
            Assert.Equal(s_crispAsrTdt[Path.GetFileNameWithoutExtension(wav)], result.Text);
        }
    }
}
