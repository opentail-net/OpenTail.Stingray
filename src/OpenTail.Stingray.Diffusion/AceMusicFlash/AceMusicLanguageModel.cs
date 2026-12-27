using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Diffusion.Songs;

namespace OpenTail.Stingray.Diffusion.AceMusicFlash;

/// <summary>
/// Writes the plan, the score and the music's words, on the processor. Its middle layers run more than once for every word: before each round, what the
/// first layers made is written over the part of the state that points the same way.
/// Reference: ComfyUI comfy/text_encoders/ace_music_flash.py (FlashLM).
/// </summary>
internal sealed class AceMusicLanguageModel : IDisposable
{
    /// <summary>The reference's defaults.</summary>
    public static readonly WordSampling PlanSampling = new(1f, 0.9f, 30, 1f, 0, ShareOfAll: true),
        ScoreSampling = new(0.7f, 0.9f, 30, 1.005f, 100, ShareOfAll: true),
        MusicSampling = new(1f, 0.95f, 100, 1.2f, 50, ShareOfAll: true);

    private const string Prefix = "lm/model.language_model.", Words = Prefix + "embed_tokens.weight", Places = "loop/initial_state";

    /// <summary>Layers of one round. The first and the last round run once, those between them <see cref="Rounds"/> times.</summary>
    private const int Round = 8;

    private const int Rounds = 2;

    /// <summary>Words read at a time.</summary>
    private const int Stretch = 512;

    /// <summary>Up to this many rows are steps of writing, not the reading of a text.</summary>
    private const int WritingRows = 8;

    private readonly IWeightLoader _weights;
    private readonly HybridLayers _layers;
    private readonly QuantizedWeightCache _products;
    private readonly float[] _norm, _scale, _decay;
    private readonly int[] _visits;
    private readonly HybridLayers.Memory[] _memory;
    private readonly List<int> _read = [];
    private readonly float[] _state;

    /// <param name="weights">Not owned.</param>
    public AceMusicLanguageModel(IWeightLoader weights)
    {
        _weights = weights;
        _layers = new HybridLayers(weights, Prefix);
        _products = new QuantizedWeightCache(weights, budgetBytes: 0);
        (_norm, _scale, _decay) = (_layers.Norm("norm.weight"), weights.ReadF32("loop/scale"), weights.ReadF32("loop/decay"));
        _state = new float[_layers.Hidden];
        int[] all = [.. Enumerable.Range(0, _layers.Count)];
        _visits = [.. all[..Round], .. Enumerable.Repeat(all[Round..^Round], Rounds).SelectMany(round => round), .. all[^Round..]];
        _memory = new HybridLayers.Memory[_visits.Length];
        Forget();
    }

    /// <summary>The most words that it can look back on.</summary>
    public int Context => _weights.TryGetRaw(Places, out _, out _, out _, out int rows, out _) ? rows : throw new InvalidDataException($"{Places} is not in the file.");

    private void Forget()
    {
        _read.Clear();
        for (int i = 0; i < _memory.Length; i++) _memory[i] = _layers.NewMemory(_visits[i]);
    }

    /// <summary>
    /// Writes words after a text. What it has read before counts if the text starts with it.
    /// </summary>
    /// <param name="first">The words that it may write begin here, and there are <paramref name="words"/> of them; besides, it may write one of <see cref="AceMusicWords.Ends"/>.</param>
    /// <param name="last">Whether the text written so far is complete.</param>
    public List<int> Write(int[] text, WordSampling how, int first, int words, int most, int seed, Func<List<int>, bool>? last = null, Action<int>? written = null)
    {
        Read(text);
        most = Math.Min(most, Context - _read.Count);
        var choice = new WordChoice(how, words, seed);
        var scores = new float[words];
        // An end among the words that it may write is scored with them.
        int[] ends = [.. AceMusicWords.Ends.Where(end => end < first || end >= first + words)];
        var endScores = new float[ends.Length];
        List<int> made = [];
        while (made.Count < most)
        {
            using var writing = SimdKernels.ForWriting();
            WeightRows.Scores(_weights, Words, _state, first, scores);
            for (int i = 0; i < ends.Length; i++) WeightRows.Scores(_weights, Words, _state, ends[i], endScores.AsSpan(i, 1));
            int place = choice.Next(scores, endScores);
            if (place >= words || AceMusicWords.Ends.Contains(first + place)) break;
            made.Add(first + place);
            written?.Invoke(made.Count);
            if (last?.Invoke(made) == true || made.Count == most) break;   // the last word is not read
            Step([first + place]);
        }
        return made;
    }

    /// <summary>What the model expects after this text, for some of its words.</summary>
    internal float[] Expected(int[] text, int first, int words)
    {
        Read(text);
        var scores = new float[words];
        WeightRows.Scores(_weights, Words, _state, first, scores);
        return scores;
    }

    private void Read(int[] text)
    {
        if (text.Length == 0 || text.Length > Context) throw new ArgumentException($"ACE-Music reads 1 to {Context} words, not {text.Length}.");
        if (text.Length < _read.Count || !text.Take(_read.Count).SequenceEqual(_read)) Forget();
        while (_read.Count < text.Length) Step(text.AsSpan(_read.Count, Math.Min(Stretch, text.Length - _read.Count)));
    }

    private void Step(ReadOnlySpan<int> words)
    {
        using var writing = SimdKernels.ForWriting(words.Length <= WritingRows);
        int rows = words.Length, from = _read.Count, d = _layers.Hidden;
        var x = WeightRows.Read(_weights, Words, words, d);
        float[] write = [];
        for (int visit = 0; visit < _visits.Length; visit++)
        {
            if (visit % Round == 0 && visit >= Round && visit < _visits.Length - Round)
            {
                bool first = visit == Round;
                if (first) write = _products.Linear("loop/projection.weight", x, default, rows, d, d);
                Inject(x, write, first ? from : null);
            }
            _layers.Run(_visits[visit], x, rows, from, _memory[visit]);
        }
        _read.AddRange(words);
        RowKernels.RmsNormRows(x[^d..], _state, 1, d, _norm, HybridLayers.Eps);
    }

    /// <summary>Puts <paramref name="write"/> in the place of what the state, faded, holds in its direction.</summary>
    /// <param name="from">In the first round the state is a learned one for each place in the text, and the projection is not scaled yet.</param>
    private void Inject(float[] x, float[] write, int? from)
    {
        int d = _scale.Length;
        DiffusionParallel.For(0, x.Length / d, row =>
        {
            Span<float> state = x.AsSpan(row * d, d), anchor = write.AsSpan(row * d, d);
            if (from is { } start)
            {
                TensorPrimitives.Multiply(anchor, _scale, anchor);
                WeightRows.Read(_weights, Places, start + row, state);
            }
            TensorPrimitives.Multiply(state, _decay, state);
            float along = TensorPrimitives.Dot(state, anchor) / (TensorPrimitives.SumOfSquares(anchor) + 1e-6f);
            TensorPrimitives.MultiplyAdd(anchor, 1 - along, state, state);
        });
    }

    public void Dispose()
    {
        _layers.Dispose();
        _products.Dispose();
    }
}
