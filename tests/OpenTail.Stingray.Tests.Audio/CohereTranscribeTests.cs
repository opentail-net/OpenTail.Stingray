using System.Text.Json;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.CohereTranscribe;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Cohere Transcribe 2.0 Nano on its real checkpoint. The English clips are checked stage by stage against the C++ reference's
/// recorded values (the committed fixture <c>Fixtures/CohereTranscribe/reference-en.json</c>: values at fixed indices, the text, the
/// tokens and the word spans). The maker's own clips are checked through the public pipeline. Runs only in the heavy suite.
/// </summary>
public sealed class CohereTranscribeTests : HeavyTestBase
{
    private const string En1Clip = "en1";
    private const string En2Clip = "en2";

    /// <summary>A stage's values may differ from the reference by this share of the reference's largest value (bfloat16 products).</summary>
    private const double StageTolerance = 0.003;

    [Fact]
    public void En1_stages_match_the_reference_and_the_transcript_is_the_makers() => CheckClip(En1Clip);

    [Fact]
    public void En2_stages_match_the_reference_and_the_transcript_is_the_makers() => CheckClip(En2Clip);

    private static void CheckClip(string name)
    {
        string folder = ModelFolder();
        using var fixture = JsonDocument.Parse(File.ReadAllBytes(FixturePath()));
        var clip = fixture.RootElement.GetProperty("clips").GetProperty(name);
        string clipPath = Path.Combine(folder, "tests", "audio", clip.GetProperty("clip").GetString()!);
        Assert.True(File.Exists(clipPath), $"Clip not found: {clipPath}");

        var (samples, rate, channels) = WavReader.ReadWav(clipPath);
        Assert.Equal(16000, rate);
        Assert.Equal(1, channels);

        var weights = CohereTranscribeWeights.Load(folder);
        int valid = CohereTranscribeMel.ValidFrames(samples.Length);
        var features = new CohereTranscribeMel().Features(samples);
        var ours = new Dictionary<string, float[]>();
        var encoded = new CohereTranscribeEncoder(weights).Forward(features, valid, (stage, states) => ours[stage] = [.. states]);
        var tokenizer = CohereTokenizer.Load(Path.Combine(folder, "tokenizer.json"));
        int[] prompt = tokenizer.Prompt("en", "verbatim");
        var scores = new List<float[]>();
        var written = new CohereTranscribeDecoder(weights, encoded.Encoded, encoded.Frames, prompt.Length + 512).Greedy(prompt, 512, scores.Add);

        var processor = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "processor_config.json"))).RootElement;
        var aligner = new CohereWordAligner(weights, tokenizer, CohereTokenizer.Load(Path.Combine(folder, "alignment_tokenizer", "tokenizer.json")),
            CharsmapOf(folder), processor.GetProperty("word_boundary_window_frames").GetInt32(),
            processor.GetProperty("word_boundary_min_duration_frames").GetInt32(), processor.GetProperty("word_boundary_penalty").GetDouble());
        var ctc = aligner.CtcLogits(encoded.TimestampStates, encoded.Frames);
        var boundaries = aligner.BoundaryLogits(encoded.BoundaryStates, encoded.Frames, features, valid);

        (ours["features"], ours["encoded"], ours["logits"], ours["ctc"], ours["boundaries"]) = (features, encoded.Encoded, scores[0], ctc, boundaries);
        var report = new List<string>();
        foreach (var (stage, values) in clip.GetProperty("stages").EnumerateObject().Select(p => (p.Name, p.Value)))
        {
            Assert.True(ours.ContainsKey(stage), $"No value of ours for stage {stage}");
            CheckStage(report, stage, ours[stage], values);
        }

        var tokens = clip.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray();
        Assert.Equal(tokens.AsEnumerable(), written.Append(weights.Config.Eos));
        report.Add($"tokens: {tokens.Length} written, identical to the reference");

        string text = tokenizer.Decode(written).Trim();
        string referenceText = clip.GetProperty("text").GetString()!;
        report.Add($"text: {(text == referenceText ? "identical" : "DIFFERS")} to the reference");

        var reference = clip.GetProperty("words").EnumerateArray()
            .Select(w => (Text: w[0].GetString()!, Start: w[1].GetInt64(), End: w[2].GetInt64())).ToList();
        var alignment = aligner.Align(text, "en", ctc, encoded.Frames, boundaries, valid);
        int identical = 0;
        for (int i = 0; i < Math.Min(reference.Count, alignment.Words.Count); i++)
        {
            var word = alignment.Words[i];
            if (word.Text == reference[i].Text && word.StartSample == reference[i].Start && word.EndSample == reference[i].End) identical++;
            else report.Add($"  word {i}: ours '{word.Text}' {word.StartSample}-{word.EndSample}, reference '{reference[i].Text}' {reference[i].Start}-{reference[i].End}");
        }
        report.Add($"words: {identical} of {reference.Count} identical (ours {alignment.Words.Count}); error '{alignment.Error}'");
        foreach (var line in report) Console.WriteLine(line);

        Assert.DoesNotContain(report, line => line.Contains("[OUTSIDE TOLERANCE]"));
        Assert.Equal(referenceText, text);
        Assert.Equal(reference.Count, identical);
    }

    /// <summary>The values at the fixture's indices must be within the tolerance of its reference values.</summary>
    private static void CheckStage(List<string> report, string stage, float[] ours, JsonElement reference)
    {
        double scale = reference.GetProperty("scale").GetDouble();
        var indices = reference.GetProperty("indices").EnumerateArray().Select(i => i.GetInt32()).ToArray();
        var values = reference.GetProperty("values").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        double maxDiff = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            Assert.True(indices[i] < ours.Length, $"{stage}: index {indices[i]} is past {ours.Length} values");
            maxDiff = Math.Max(maxDiff, Math.Abs(ours[indices[i]] - values[i]));
        }
        double limit = StageTolerance * scale;
        string flag = maxDiff <= limit ? string.Empty : " [OUTSIDE TOLERANCE]";
        report.Add($"{stage}: max |diff| {maxDiff:G4} at {indices.Length} sampled values, tolerance {limit:G4} (of reference max {scale:G4}){flag}");
    }

    /// <summary>
    /// Every clip in the maker's samples.json, through the public pipeline: the text must equal the transformers' verbatim transcript, and each
    /// word the maker's word and its times, which the maker rounds to 0.01 s.
    /// </summary>
    [Fact]
    public void Maker_clips_give_the_makers_text_and_word_times()
    {
        string folder = ModelFolder();
        using var pipeline = CohereTranscribePipeline.Load(folder);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "tests", "samples.json")));
        var failures = new List<string>();
        int clips = 0, textSame = 0, words = 0, wordsSame = 0;
        foreach (var sample in doc.RootElement.GetProperty("samples").EnumerateArray())
        {
            clips++;
            string audio = sample.GetProperty("audio").GetString()!;
            string language = sample.GetProperty("language").GetString()!;
            var verbatim = sample.GetProperty("outputs").GetProperty("verbatim");
            string makerText = verbatim.GetProperty("transcript").GetString()!;
            var (pcm, rate, _) = WavReader.ReadWav(Path.Combine(folder, "tests", audio));

            var result = pipeline.Transcribe(new SpeechToTextRequest { AudioSamples = pcm, SampleRate = rate, Language = language, EnableTimestamps = true });
            if (result.Text == makerText) textSame++;
            else failures.Add($"{audio}: text\n    ours  '{result.Text}'\n    maker '{makerText}'");

            var makerWords = verbatim.GetProperty("words").EnumerateArray()
                .Select(w => (Word: w[0].GetString()!, Start: w[1].GetDouble(), End: w[2].GetDouble())).ToList();
            words += makerWords.Count;
            if (result.Segments.Count != makerWords.Count) failures.Add($"{audio}: {result.Segments.Count} words, maker {makerWords.Count}");
            for (int i = 0; i < Math.Min(makerWords.Count, result.Segments.Count); i++)
            {
                var ours = result.Segments[i];
                var theirs = makerWords[i];
                bool same = ours.Text == theirs.Word
                    && Math.Abs(ours.Start.TotalSeconds - theirs.Start) <= 0.011
                    && Math.Abs(ours.End.TotalSeconds - theirs.End) <= 0.011;
                if (same) wordsSame++;
                else failures.Add($"{audio}: word {i} ours '{ours.Text}' {ours.Start.TotalSeconds:F3}-{ours.End.TotalSeconds:F3}, maker '{theirs.Word}' {theirs.Start:F2}-{theirs.End:F2}");
            }
        }
        foreach (var failure in failures) Console.WriteLine(failure);
        Console.WriteLine($"clips {clips}: texts identical {textSame}; words identical {wordsSame} of {words}; {failures.Count} differences listed above");
        Assert.Empty(failures);
    }

    private static string ModelFolder() =>
        Environment.GetEnvironmentVariable("COHERE_TRANSCRIBE_DIR")
        ?? AudioTestPaths.FindRepoPathOrModel("models/_models/stt/cohere-transcribe-2-nano")
        ?? throw new InvalidOperationException("The Cohere Transcribe 2.0 Nano folder was not found; set COHERE_TRANSCRIBE_DIR.");

    private static string FixturePath() =>
        AudioTestPaths.FindRepoOrModel("tests/OpenTail.Stingray.Tests.Audio/Fixtures/CohereTranscribe/reference-en.json")
        ?? throw new FileNotFoundException("The Cohere reference fixture is missing: tests/OpenTail.Stingray.Tests.Audio/Fixtures/CohereTranscribe/reference-en.json");

    private static PrecompiledCharsmap CharsmapOf(string folder)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "tokenizer.json")));
        return new PrecompiledCharsmap(Convert.FromBase64String(FindCharsmap(doc.RootElement.GetProperty("normalizer"))!));
    }

    private static string? FindCharsmap(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.Object)
            foreach (var prop in element.EnumerateObject())
            {
                if (prop.Name == "precompiled_charsmap") return prop.Value.GetString();
                if (FindCharsmap(prop.Value) is { } found) return found;
            }
        else if (element.ValueKind == JsonValueKind.Array)
            foreach (var item in element.EnumerateArray())
                if (FindCharsmap(item) is { } found) return found;
        return null;
    }
}
