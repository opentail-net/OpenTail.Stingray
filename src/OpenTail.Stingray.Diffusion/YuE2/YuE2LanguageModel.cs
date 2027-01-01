using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion.Songs;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Diffusion.YuE2;

/// <summary>Writes the score and then the music's words, one after another, with the text engine on the processor.</summary>
internal sealed class YuE2LanguageModel : IDisposable
{
    private readonly YuE2LanguageSource _source;
    private readonly Cpu.CpuBackend _processor = new();
    private readonly ForwardPass _pass;

    /// <summary>The reference's defaults.</summary>
    public static WordSampling ScoreSampling { get; } = new(0.7f, 0.9f, 30, 1.005f, 100, 32);

    /// <inheritdoc cref="ScoreSampling"/>
    public static WordSampling MusicSampling { get; } = new(1f, 0.95f, 100, 1.2f, 50, 200);

    /// <summary>The words read and written so far.</summary>
    private int _length;

    /// <param name="words">The most words that will be read and written.</param>
    /// <param name="compact">Hold the weights in 8 bits.</param>
    public YuE2LanguageModel(SafetensorsLoader file, int words = YuE2Tokens.Context, bool compact = true)
    {
        _source = new YuE2LanguageSource(file, compact);
        _pass = new ForwardPass(_source, _processor, ArchitectureModelResolver.ResolveHyperparams(_source), maxContextLength: words) { SkipOutputProjection = true };
    }

    /// <summary>Reads some words, after those read and written before.</summary>
    /// <param name="scores">What the model expects next, for every word of the vocabulary.</param>
    public void Read(int[] words, out float[] scores)
    {
        // While it writes, only the words that may come next are scored, from the state. After a text every word is.
        _pass.SkipOutputProjection = false;
        try { scores = _pass.Prefill(words, _length).ToArray(); }
        finally { _pass.SkipOutputProjection = true; }
        _length += words.Length;
    }

    /// <summary>Writes the score that belongs to the prompt read before.</summary>
    public List<int> WriteScore(float[] scores, WordSampling how, int most, int seed, Action<int>? written = null) =>
        Write(scores, how, 0, YuE2Tokens.TextWords, YuE2Tokens.ScoreEnd, most, seed, written, out _);

    /// <summary>Writes the music's words, numbered as in the vocabulary.</summary>
    public List<int> WriteMusic(float[] scores, WordSampling how, int most, int seed, Action<int>? written = null) => WriteMusic(scores, how, most, seed, out _, written);

    /// <param name="last">What the model expects after the last word: the end, then every music word.</param>
    internal List<int> WriteMusic(float[] scores, WordSampling how, int most, int seed, out float[] last, Action<int>? written = null) =>
        Write(scores, how, YuE2Tokens.FirstCode, YuE2Tokens.Codes, YuE2Tokens.MusicEnd, most, seed, written, out last);

    /// <summary>Writes until the end word, or as many words as allowed. The end word is not read by the model: the next text starts with it.</summary>
    private List<int> Write(float[] all, WordSampling how, int first, int words, int end, int most, int seed, Action<int>? written, out float[] last)
    {
        List<int> text = [];
        var choice = new WordChoice(how, words, seed);
        var scores = all.AsSpan(first, words).ToArray();
        float[] ending = [all[end]];
        while (text.Count < most)
        {
            int place = choice.Next(scores, ending);
            if (place == words) break;
            int word = first + place;
            text.Add(word);
            written?.Invoke(text.Count);
            // Only the words that may come next are scored: a sixth of the vocabulary while it writes music.
            _pass.Forward(word, _length++);
            var state = _pass.LastHidden;
            _source.Scores(state, first, scores);
            _source.Scores(state, end, ending);
        }
        last = [.. ending, .. scores];
        return text;
    }

    public void Dispose()
    {
        _pass.Dispose();
        _processor.Dispose();
        _source.Dispose();
    }
}
