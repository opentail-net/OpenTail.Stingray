using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using OpenTail.Stingray.Audio.Kyutai;

namespace OpenTail.Stingray.Audio.NeuTtsMini;

/// <summary>What NeuTTS Mini 1 reads: words in pieces, with a sign between two spoken words.</summary>
internal sealed class NeuTtsMiniText
{
    private const int FirstLanguage = 4001, NextWord = 4010, SpeechFollows = 4011;
    private readonly SentencePieceUnigram _pieces;
    private readonly string[] _languages;

    internal NeuTtsMiniText(GgufModel model)
    {
        T[] list<T>(string key, Func<object, T> read) => [.. ((System.Collections.IEnumerable)model.Metadata[key]!).Cast<object>().Select(read)];
        _languages = list("minitts.languages", static x => x.ToString()!);
        _pieces = SentencePieceUnigram.FromPieces(list("minitts.spm.pieces", static x => x.ToString()!), list("minitts.spm.scores", Convert.ToSingle), list("minitts.spm.types", Convert.ToInt32), Convert.ToInt32(model.Metadata["minitts.spm.unk_id"]));
    }

    private int Language(string language) => Array.IndexOf(_languages, language) is >= 0 and var at ? FirstLanguage + at : throw new ArgumentException($"NeuTTS Mini does not speak '{language}'.");

    private static IEnumerable<string> Words(string text) => text.Replace('“', '"').Replace('”', '"').Replace('„', '"').Replace('‘', '\'').Replace('’', '\'').Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
    private IEnumerable<int> Pieces(string word) => _pieces.Encode(word, newWord: false).Select(static id => id + 1);

    /// <summary>The text of the voice's recording and then the new one, and how many words of the new one are spoken.</summary>
    internal (int[] Ids, int Words) Prompt(string language, string recorded, string text)
    {
        List<int> ids = [Language(language), SpeechFollows];
        bool spokenBefore = false;
        int words = 0;
        foreach (var (word, isNew) in Words(recorded).Select(static word => (word, false)).Concat(Words(text).Select(static word => (word, true))))
        {
            bool spoken = word.Any(char.IsLetterOrDigit);
            if (ids.Count == 2 || (spoken && spokenBefore)) ids.Add(NextWord);
            spokenBefore |= spoken;
            if (spoken && isNew) words++;
            ids.AddRange(Pieces(word));
        }
        return ([.. ids], words);
    }

    /// <summary>A recording's text, and to which word each piece of it belongs.</summary>
    internal (int[] Ids, int[] WordOf) Recorded(string language, string text)
    {
        var pieces = Words(text).SelectMany((word, index) => Pieces(word).Select(id => (id, index))).ToArray();
        return ([Language(language), .. pieces.Select(static piece => piece.id)], [.. pieces.Select(static piece => piece.index)]);
    }
}

/// <summary>
/// NeuTTS Mini 1 from Neuphonic: a small voice at 24 kHz with 22 speakers, which also copies a voice from a recording and its text. English is checked; German, French, Spanish, Italian and Portuguese
/// speakers are in the file too. Chinese, Japanese and Korean need their writing turned into sounds first, which is not here. Reads audio.cpp's packed .gguf file; ported from its <c>src/models/neutts_mini</c>.
/// </summary>
public sealed class NeuTtsMiniPipeline : ITextToSpeechPipeline
{
    public const string DefaultVoice = "amelia";
    public const int DefaultSeed = 1234;

    /// <summary>The longest text said at once, and the most frames for it: 30 seconds.</summary>
    private const int LongestPiece = 240, LongestSpeech = 375;

    private static readonly string[] s_languages = ["en", "de", "fr", "es", "it", "pt"];

    /// <param name="Frames">The recording, [count, 512].</param>
    /// <param name="Events">Its frames (-1) with the beginnings and lengths of its words between them.</param>
    internal sealed record Speaker(string Language, string Text, float[] Frames, int[] Events);

    private readonly GgufModel _model;
    private readonly NeuTtsMiniText _text;
    private readonly NeuTtsMiniNetwork _network;
    private readonly NeuTtsMiniCodec _codec;
    private readonly Dictionary<string, Speaker> _speakers = new(StringComparer.OrdinalIgnoreCase);
    private (string Path, string Text, string Language, Speaker Speaker)? _copied; // the last recording, for the next sentence

    public string Architecture => "NeuTTS-Mini-1";
    public int DefaultSampleRate => 24000;

    /// <summary>The names of the speakers, English ones first.</summary>
    public IReadOnlyList<string> Voices => [.. _speakers.OrderBy(static speaker => Array.IndexOf(s_languages, speaker.Value.Language)).Select(static speaker => speaker.Key)];

    private NeuTtsMiniPipeline(GgufModel model)
    {
        _model = model;
        var file = new AudioCppPackedTensorSource(model);
        (_text, _network, _codec) = (new(model), new(file), new(file, model));
        var files = AudioCppEmbeddedFiles.ReadAll(model);
        using var voices = JsonDocument.Parse(files["voices/voices.json"]);
        foreach (var voice in voices.RootElement.EnumerateObject())
            if (voice.Value.GetProperty("language").GetString() is { } language && s_languages.Contains(language))
                _speakers[voice.Name] = Stored(files[$"voices/{voice.Name}.mtv"], language, voice.Value.GetProperty("transcript").GetString()!);
    }

    public static NeuTtsMiniPipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"NeuTTS Mini model file not found: {modelPath}", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new NeuTtsMiniPipeline(model); }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private static Speaker Stored(byte[] file, string language, string text)
    {
        var sizes = MemoryMarshal.Cast<byte, int>(file.AsSpan(4, 12));
        int frames = sizes[0] * sizes[1] * sizeof(float);
        if (!file.AsSpan(0, 4).SequenceEqual("MTV1"u8) || sizes[1] != NeuTtsMiniCodec.VoiceSize || file.Length != 16 + frames + sizes[2] * sizeof(int)) throw new InvalidDataException("NeuTTS Mini: a voice in the file cannot be read.");
        return new(language, text, MemoryMarshal.Cast<byte, float>(file.AsSpan(16, frames)).ToArray(), MemoryMarshal.Cast<byte, int>(file.AsSpan(16 + frames)).ToArray());
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        var speaker = SpeakerFor(request);
        var pcm = new List<float>();
        ulong seed = (ulong)(uint)(request.Seed ?? DefaultSeed);
        foreach (string piece in TtsStreamingHelper.SplitToFit(request.Text, static text => text.Length <= LongestPiece).SelectMany(piece =>
            TtsStreamingHelper.SayWhole(piece, shortest: 40, text => Say(text, request.Language, speaker, seed++) is { } speech ? ((text, speech), true) : ((text, Array.Empty<float>()), false)).Select(said => { pcm.AddRange(said.Item2); return said.text; }))) _ = piece;
        var result = new AudioGenerationResult([.. pcm], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) => TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    /// <summary>The speech for a text, or nothing when it did not end in time.</summary>
    internal float[]? Say(string text, string? language, Speaker speaker, ulong seed)
    {
        var (ids, words) = _text.Prompt(language ?? speaker.Language, speaker.Text, text);
        if (words == 0) return [];
        if (_network.Say(ids, words, _codec.ToNetwork(speaker.Frames), speaker.Events, seed, LongestSpeech) is not { } said) return null;
        float[] speech = _codec.Decode(speaker.Frames, _codec.FromNetwork(said.Frames));
        return speech[Math.Min(speech.Length, said.Early * (NeuTtsMiniCodec.SamplesPerFrame / 4))..];
    }

    internal Speaker SpeakerFor(AudioGenerationRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.ReferenceAudioPath))
            return string.IsNullOrWhiteSpace(request.Voice) || request.Voice == "af_heart" ? _speakers[DefaultVoice]
                : _speakers.GetValueOrDefault(request.Voice.Trim()) ?? throw new ArgumentException($"NeuTTS Mini has no voice '{request.Voice}'. Its voices: {string.Join(", ", Voices)}.");
        if (string.IsNullOrWhiteSpace(request.ReferenceText)) throw new ArgumentException("NeuTTS Mini copies a voice from a recording and its exact text: give the text too.");
        string language = request.Language ?? "en";
        if (_copied is { } last && (last.Path, last.Text, last.Language) == (request.ReferenceAudioPath, request.ReferenceText, language)) return last.Speaker;
        var (samples, rate, _) = WavReader.ReadWav(request.ReferenceAudioPath);
        var speaker = Copy(rate == DefaultSampleRate ? samples : AudioResampler.Resample(samples, rate, DefaultSampleRate), request.ReferenceText, language);
        _copied = (request.ReferenceAudioPath, request.ReferenceText, language, speaker);
        return speaker;
    }

    /// <summary>The voice of a recording at 24 kHz, with the places of its words.</summary>
    internal Speaker Copy(float[] samples, string text, string language)
    {
        var (ids, wordOf) = _text.Recorded(language, text);
        float[] frames = _codec.Encode(NeuTtsMiniCodec.Prepare(samples));
        int count = frames.Length / NeuTtsMiniCodec.VoiceSize, pieces = wordOf.Length, words = pieces == 0 ? 0 : wordOf[^1] + 1;
        if (words == 0 || words > count || pieces > 6 * count) throw new ArgumentException("NeuTTS Mini: the text does not fit the recording.");
        return new(language, text, frames, Places(_network.Follow(ids, _codec.ToNetwork(frames)), wordOf, count, words));
    }

    /// <summary>The likeliest places of the words in <paramref name="count"/> frames, one after the other, with silence allowed before and after them, as the network writes them.</summary>
    internal static int[] Places(float[] looks, int[] wordOf, int count, int words)
    {
        int states = words + 2, pieces = wordOf.Length;
        double[] costs = new double[states], seen = new double[states];
        Array.Fill(costs, double.NegativeInfinity);
        costs[0] = 0;
        var moved = new bool[count * states];
        for (int t = 0; t < count; t++)
        {
            Array.Clear(seen);
            for (int j = 0; j < pieces; j++) seen[1 + wordOf[j]] += looks[t * pieces + j];
            double all = Math.Max(1e-9, seen.Sum());
            for (int state = states - 1; state >= 0; state--)
            {
                double before = state > 0 ? costs[state - 1] : double.NegativeInfinity;
                moved[t * states + state] = before > costs[state];
                costs[state] = Math.Max(costs[state], before) + Math.Log(state == 0 || state == states - 1 ? 0.02 : 1e-6 + seen[state] / all);
            }
        }
        var edges = new int[words + 1];
        Array.Fill(edges, count);
        for (int t = count - 1, state = costs[^1] >= costs[words] ? words + 1 : words; t >= 0; t--)
            if (moved[t * states + state]) edges[--state] = t;

        // The heads lag behind the speech by about 110 ms. In ticks of 20 ms, at least one for every word.
        int end = 4 * count, last = Math.Min(end, 4 * edges[words] + 5);
        for (int i = words - 1; i >= 0; i--) last = edges[i] = Math.Min(last - 1, 4 * edges[i] + 6);
        edges[words] = Math.Min(end, 4 * edges[words] + 5);

        var events = new List<int>();
        int written = 0;
        void mark(int tick, int first)
        {
            for (; written < tick / 4; written++) events.Add(-1);
            events.Add(first + tick % 4);
        }
        for (int i = 0; i < words; i++)
        {
            int from = edges[i], to = Math.Min(from + 99, edges[i + 1]), gap = (i + 1 == words ? end : edges[i + 1]) - to;
            if (gap > 100) throw new ArgumentException("NeuTTS Mini: the recording has a pause of more than two seconds.");
            mark(from, NeuTtsMiniNetwork.Events.WordStart);
            events.Add(NeuTtsMiniNetwork.Events.Ticks + to - from);
            mark(to, NeuTtsMiniNetwork.Events.WordEnd);
            if (gap > 0) events.Add(NeuTtsMiniNetwork.Events.Ticks + gap);
        }
        events.AddRange(Enumerable.Repeat(-1, count - written));
        return [.. events];
    }

    public void Dispose() => _model.Dispose();
}
