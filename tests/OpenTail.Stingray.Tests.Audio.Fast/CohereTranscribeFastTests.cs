using OpenTail.Stingray.Audio.CohereTranscribe;
using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>
/// Cohere Transcribe pieces that need no model file: the mersenne twister, the cutter, the tokenizer, the prompt, the CTC search,
/// the boundary refinement and the spectrogram's invariants.
/// </summary>
public sealed class CohereTranscribeFastTests
{
    [Fact]
    public void MersenneTwister_matches_the_standard_default_engine()
    {
        var engine = new MersenneTwister(5489);
        Assert.Equal(3499211612u, engine.NextUInt32());
        for (int i = 1; i < 9999; i++) engine.NextUInt32();
        Assert.Equal(4123659995u, engine.NextUInt32());
    }

    [Fact]
    public void Planner_cuts_a_long_recording_at_its_quietest_window()
    {
        var mono = new float[1_000_000];
        Array.Fill(mono, 0.1f);
        Array.Clear(mono, 496_000, 4_000);

        var chunks = CohereTranscribeChunking.Plan(mono);

        Assert.Equal(2, chunks.Count);
        Assert.Equal((0, 496_000), chunks[0]);
        Assert.Equal((496_000, 1_000_000), chunks[1]);
    }

    [Fact]
    public void Planner_keeps_a_short_recording_whole()
    {
        var chunks = CohereTranscribeChunking.Plan(new float[1000]);
        Assert.Equal(new[] { (0, 1000) }, chunks);
    }

    [Fact]
    public void Planner_refuses_an_empty_recording()
    {
        Assert.Throws<ArgumentException>(() => CohereTranscribeChunking.Plan(ReadOnlySpan<float>.Empty));
    }

    [Fact]
    public void Short_tail_takes_samples_from_the_piece_before_it()
    {
        var chunks = new List<(int Start, int End)> { (0, 1000), (1000, 1100) };
        CohereTranscribeChunking.MergeShortTail(chunks);
        Assert.Equal(new[] { (0, 780), (780, 1100) }, chunks);
    }

    [Fact]
    public void Short_tail_is_refused_when_the_piece_before_is_too_short_to_give_it()
    {
        var chunks = new List<(int Start, int End)> { (0, 100), (100, 150) };
        Assert.Throws<InvalidDataException>(() => CohereTranscribeChunking.MergeShortTail(chunks));
    }

    [Fact]
    public void Prompt_is_marker_context_transcript_punctuation_mode_language_in_order()
    {
        var tokenizer = SmallTokenizer();
        Assert.Equal(new[] { 0, 9, 10, 11, 12, 7 }, tokenizer.Prompt("en", "verbatim"));
        Assert.Equal(new[] { 0, 9, 10, 11, 12, 8 }, tokenizer.Prompt(string.Empty, "verbatim"));
        Assert.Equal(new[] { 0, 9, 10, 11, 12, 8 }, tokenizer.Prompt("auto", "verbatim"));
        Assert.Throws<InvalidDataException>(() => tokenizer.Prompt("en", "fancy"));
    }

    [Fact]
    public void Tokenizer_merges_by_rank_and_decodes_the_word_marker_away()
    {
        var tokenizer = SmallTokenizer();
        Assert.Equal(new[] { 6 }, tokenizer.Encode("\u2581cat"));
        Assert.Equal("cat", tokenizer.Decode([6]));
    }

    [Fact]
    public void Tokenizer_falls_back_to_bytes_for_a_character_it_lacks()
    {
        var tokenizer = SmallTokenizer();
        Assert.Equal(new[] { 13, 14 }, tokenizer.Encode("\u00e9"));
        Assert.Equal("\u00e9", tokenizer.Decode([13, 14]));
    }

    [Fact]
    public void Viterbi_places_each_label_on_its_own_frame()
    {
        var scores = Scores(4, 4, (0, 0), (1, 3), (2, 1), (3, 3));
        int[] path = CohereWordAligner.AlignPath(scores, 4, [0, 1], classes: 4, blank: 3);
        Assert.Equal(new[] { 1, 2, 3, 4 }, path);
    }

    [Fact]
    public void Viterbi_puts_a_blank_between_a_repeated_label()
    {
        var scores = Scores(3, 4, (0, 0), (1, 3), (2, 0));
        int[] path = CohereWordAligner.AlignPath(scores, 3, [0, 0], classes: 4, blank: 3);
        Assert.Equal(new[] { 1, 2, 3 }, path);
    }

    [Fact]
    public void Boundary_refinement_moves_each_end_onto_its_strongest_frame()
    {
        // Frames 0..29. The start channel peaks at frame 10 and the end channel at frame 20; the window is 5 frames around the anchors 8 and 22.
        var logits = new float[30 * 2];
        for (int f = 0; f < 30; f++)
        {
            logits[f * 2] = f == 10 ? 10f : -10f;
            logits[f * 2 + 1] = f == 20 ? 10f : -10f;
        }
        var words = new[] { ("w", 8L * 160, 22L * 160) };

        bool ok = CohereWordAligner.RefineBoundaries(words, logits, window: 5, minDuration: 2, penalty: 0.0);

        Assert.True(ok);
        Assert.Equal(("w", 10L * 160, 20L * 160), words[0]);
    }

    [Fact]
    public void Spectrogram_has_one_row_per_whole_hop_and_each_band_is_normalised()
    {
        var random = new Random(3);
        var samples = new float[16_005];
        for (int i = 0; i < samples.Length; i++) samples[i] = (float)(random.NextDouble() - 0.5);

        var features = new CohereTranscribeMel().Features(samples);
        int valid = CohereTranscribeMel.ValidFrames(samples.Length);

        Assert.Equal(100, valid);
        Assert.Equal(valid * 128, features.Length);
        for (int m = 0; m < 128; m++)
        {
            double mean = 0, square = 0;
            for (int t = 0; t < valid; t++) mean += features[t * 128 + m];
            mean /= valid;
            for (int t = 0; t < valid; t++)
            {
                double d = features[t * 128 + m] - mean;
                square += d * d;
            }
            Assert.InRange(Math.Abs(mean), 0, 1e-4);
            Assert.InRange(square / (valid - 1), 0.999, 1.001);
        }
    }

    [Fact]
    public void Dither_is_deterministic_for_a_given_length()
    {
        var samples = new float[400];
        for (int i = 0; i < samples.Length; i++) samples[i] = MathF.Sin(i * 0.05f) * 0.3f;
        var first = new CohereTranscribeMel().Features(samples);
        var second = new CohereTranscribeMel().Features(samples);
        Assert.Equal(first, second);
    }

    /// <summary>Vocabulary ids: 0 word marker, 1-6 pieces of "cat", 7 en, 8 unklang, 9-12 markers, 13-14 the bytes of é.</summary>
    private static CohereTokenizer SmallTokenizer()
    {
        string[] vocab = ["\u2581", "c", "a", "t", "\u2581c", "at", "\u2581cat", "<|en|>", "<|unklang|>", "<|startofcontext|>",
            "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<0xC3>", "<0xA9>"];
        var merges = new List<(string, string)> { ("\u2581", "c"), ("a", "t"), ("\u2581c", "at") };
        return new CohereTokenizer(vocab, merges);
    }

    /// <summary>Score rows of a fixed low value, with the given (row, class) entries set to zero.</summary>
    private static float[] Scores(int rows, int classes, params (int Row, int Class)[] peaks)
    {
        var scores = new float[rows * classes];
        Array.Fill(scores, -10f);
        foreach (var (row, cls) in peaks) scores[row * classes + cls] = 0f;
        return scores;
    }
}
