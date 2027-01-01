using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>How the original Chatterbox speaks. The values are the maker's own for the multilingual model.</summary>
/// <param name="Exaggeration">How much feeling, 0.25 to 2; the maker calls 0.5 neutral.</param>
/// <param name="Guidance">How closely the speech keeps to the text; 0 turns the second pass off.</param>
/// <param name="Temperature">0 always takes the likeliest token.</param>
/// <param name="RepetitionPenalty">Divides the score of every token that was spoken before.</param>
/// <param name="MinP">Leaves out tokens less likely than this share of the likeliest one.</param>
public sealed record ChatterboxOptions(float Exaggeration = 0.5f, float Guidance = 0.5f, float Temperature = 0.8f, float RepetitionPenalty = 1.2f, float MinP = 0.05f);

/// <summary>
/// Text tokens to speech tokens (the maker's <c>t3.py</c>): the voice input (speaker, 32 rows that sum up the reference clip, feeling), the text
/// and the start token go through the layers, then one token follows another. With guidance a second pass runs beside the first that sees no text.
/// </summary>
internal sealed class ChatterboxTextModel : IDisposable
{
    public const int StartText = 255, StopText = 0, StartSpeech = 6561, StopSpeech = 6562, MaxSpeech = 1000, MaxText = 900;
    private const int Width = ChatterboxT3Weights.Width, Context = 2048;

    private readonly ChatterboxT3Weights _weights;
    private readonly CpuBackend _backend = new();
    private readonly ForwardPass _pass;

    public ChatterboxTextModel(ChatterboxT3Weights weights)
    {
        _weights = weights;
        var hp = ArchitectureModelResolver.ResolveHyperparams(weights.Metadata);
        _pass = new ForwardPass(weights, _backend, hp, Context) { PromptsInFloat = true };
    }

    /// <summary>The speech tokens, without the one that ends them, and whether the speech ended by itself.</summary>
    public (List<int> Speech, bool Ended) Generate(ChatterboxVoice voice, IReadOnlyList<int> text, ChatterboxOptions options, Random rng, CancellationToken ct = default)
    {
        var speech = new List<int>();
        var spoken = new HashSet<int> { StartSpeech };
        foreach (float[] scores in Scores(voice, text, options, speech))
        {
            ct.ThrowIfCancellationRequested();
            int next = Pick(scores, spoken, options, rng);
            if (next == StopSpeech) return (speech, true);
            speech.Add(next);
            spoken.Add(next);
        }
        return (speech, false);
    }

    /// <summary>
    /// The scores of every token that can come next, again and again: before each new round the caller adds the token that was chosen to
    /// <paramref name="speech"/>. The array is the same each time.
    /// </summary>
    internal IEnumerable<float[]> Scores(ChatterboxVoice voice, IReadOnlyList<int> text, ChatterboxOptions options, IReadOnlyList<int> speech)
    {
        int[] letters = [StartText, .. text, StopText];
        if (letters.Length > MaxText + 2) throw new ArgumentException($"Chatterbox reads at most {MaxText} text tokens at once, got {text.Count}.", nameof(text));
        float[] input = Input(voice, letters, options.Exaggeration, withText: true);
        int at = input.Length / Width;
        bool guided = options.Guidance > 0;

        using PagedKvCache led = _pass.CreateCache(), free = _pass.CreateCache();
        _pass.PrefillEmbeddingsWithCache(input, at, led, 0);
        if (guided) _pass.PrefillEmbeddingsWithCache(Input(voice, letters, options.Exaggeration, withText: false), at, free, 0);

        // With guidance both rows, which are the same, go through the layers together, so that the weights are read once.
        PagedKvCache[] caches = guided ? [led, free] : [led];
        var positions = new int[caches.Length];
        var step = new float[Width];
        var rows = new float[caches.Length * Width];
        var scores = new float[ChatterboxT3Weights.SpeechVocabulary];
        SpeechRow(StartSpeech, 0, step);
        Feed(at++); // the maker gives the start token twice, both times with the first position
        for (int i = 0; i < MaxSpeech; i++)
        {
            if (i > 0) SpeechRow(speech[i - 1], i, step);
            Feed(at++);
            yield return scores;
        }

        void Feed(int position)
        {
            for (int i = 0; i < caches.Length; i++) step.CopyTo(rows, i * Width);
            Array.Fill(positions, position);
            float[][] next = _pass.BatchForwardEmbeddings(rows, positions, caches);
            next[0].CopyTo(scores, 0);
            if (guided)
                for (int t = 0; t < scores.Length; t++) scores[t] += options.Guidance * (scores[t] - next[1][t]);
        }
    }

    /// <summary>The voice input, then the text. Without text only the letters' positions stay: that is what the second pass sees.</summary>
    internal float[] Input(ChatterboxVoice voice, int[] letters, float exaggeration, bool withText)
    {
        float[][] about = VoiceRows(voice, exaggeration);
        var rows = new float[(about.Length + letters.Length) * Width];
        for (int i = 0; i < about.Length; i++) about[i].CopyTo(rows, i * Width);
        for (int i = 0; i < letters.Length; i++)
        {
            var row = rows.AsSpan((about.Length + i) * Width, Width);
            _weights.TextPositions.AsSpan(i * Width, Width).CopyTo(row);
            if (withText) TensorPrimitives.Add(row, _weights.TextEmbedding.AsSpan(letters[i] * Width, Width), row);
        }
        return rows;
    }

    /// <summary>One row for the speaker, 32 that sum up the reference clip, one for the feeling (<c>cond_enc.py</c>).</summary>
    internal float[][] VoiceRows(ChatterboxVoice voice, float exaggeration)
    {
        var feeling = new float[Width];
        TensorPrimitives.Multiply(_weights.EmotionWeight, exaggeration, feeling);
        float[] speaker = DenseKernels.Linear(voice.Speaker, _weights.SpeakerWeight, _weights.SpeakerBias, ChatterboxT3Weights.SpeakerWidth, Width);
        if (voice.TextPrompt.Length == 0) return [speaker, feeling];

        var clip = new float[voice.TextPrompt.Length][];
        for (int i = 0; i < clip.Length; i++) SpeechRow(voice.TextPrompt[i], i, clip[i] = new float[Width]);
        var queries = new float[_weights.Queries.Length / Width][];
        for (int i = 0; i < queries.Length; i++) queries[i] = _weights.Queries.AsSpan(i * Width, Width).ToArray();

        // The same attention block twice: the 32 rows look at the clip, then at each other.
        var (norm, toQ, toK, toV, proj) = (_weights.Perceiver("norm"), _weights.Perceiver("to_q"), _weights.Perceiver("to_k"), _weights.Perceiver("to_v"), _weights.Perceiver("proj_out"));
        float[][] heard = Look(queries, clip);
        return [speaker, .. Look(heard, heard), feeling];

        float[][] Look(float[][] x, float[][] from)
        {
            const int heads = 4;
            float[][] asking = DenseKernels.LayerNormRows(x, norm.Weight, norm.Bias), asked = DenseKernels.LayerNormRows(from, norm.Weight, norm.Bias);
            float[][] found = DenseKernels.AttentionRows(Times(asking, toQ), Times(asked, toK), Times(asked, toV), heads);
            found = Times(found, proj);
            for (int i = 0; i < x.Length; i++) TensorPrimitives.Add(x[i], found[i], found[i]);
            return found;
        }

        static float[][] Times(float[][] x, (float[] Weight, float[] Bias) m) => DenseKernels.LinearBatchedRows(x, m.Weight, m.Bias, Width, Width);
    }

    private void SpeechRow(int token, int position, Span<float> row) =>
        TensorPrimitives.Add(_weights.SpeechEmbedding.AsSpan(token * Width, Width), _weights.SpeechPositions.AsSpan(position * Width, Width), row);

    /// <summary>The next token: repetition penalty, temperature, min-p, then a draw.</summary>
    internal static int Pick(Span<float> scores, IReadOnlySet<int> spoken, ChatterboxOptions options, Random rng)
    {
        foreach (int t in spoken) scores[t] = scores[t] < 0 ? scores[t] * options.RepetitionPenalty : scores[t] / options.RepetitionPenalty;
        if (options.Temperature <= 0) return TensorPrimitives.IndexOfMax(scores);

        float most = TensorPrimitives.Max(scores);
        var shares = new float[scores.Length]; // next to the likeliest, which has 1
        double sum = 0;
        for (int t = 0; t < shares.Length; t++)
        {
            float share = MathF.Exp((scores[t] - most) / options.Temperature);
            if (share >= options.MinP) sum += shares[t] = share;
        }
        double draw = rng.NextDouble() * sum;
        int pick = 0;
        for (int t = 0; t < shares.Length; t++)
        {
            if (shares[t] == 0) continue;
            pick = t;
            if ((draw -= shares[t]) < 0) break;
        }
        return pick;
    }

    public void Dispose()
    {
        _pass.Dispose();
        _backend.Dispose();
    }
}
