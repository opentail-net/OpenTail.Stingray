namespace OpenTail.Stingray.Audio.Supertonic;

/// <summary>
/// Supertonic 3 as one <see cref="ITextToSpeechPipeline"/>, from audio.cpp's packed file (<c>supertonic-3-orig.gguf</c>, 454 MB), which holds the makers' weights unchanged, the character table and
/// ten voices. 44.1 kHz, 31 languages. It works out how long a text takes, then all of its sound at once in a few steps (<see cref="AudioGenerationRequest.Steps"/>). It does not copy voices.
/// </summary>
public sealed class SupertonicPipeline : ITextToSpeechPipeline
{
    public const int DefaultSteps = 8, DefaultSeed = 1234;

    /// <summary>The makers' own pace, which <see cref="AudioGenerationRequest.Speed"/> is relative to, their pause between two pieces in seconds, and the characters that a piece may have.</summary>
    private const float UsualPace = 1.05f, Pause = 0.3f;
    private const int PieceLength = 300, DensePieceLength = 120;
    private const string UsualVoice = "F1", VoiceFolder = "voice_styles/";

    internal sealed record Voice(float[] Style, float[] Pace);

    private readonly SupertonicText _text;
    private readonly SupertonicDuration _duration;
    private readonly SupertonicTextEncoder _encoder;
    private readonly SupertonicFlow _flow;
    private readonly SupertonicVocoder _vocoder;
    private readonly SortedDictionary<string, Voice> _voices = new(StringComparer.OrdinalIgnoreCase);

    public string Architecture => "Supertonic-3";
    public int DefaultSampleRate => SupertonicVocoder.SampleRate;

    /// <summary>The ready voices: <c>F1</c> to <c>F5</c> and <c>M1</c> to <c>M5</c>.</summary>
    public IReadOnlyCollection<string> Voices => _voices.Keys;

    private SupertonicPipeline(GgufModel file)
    {
        if (file.GetMetadata("audiocpp.model_spec.family", "") != "supertonic") throw new InvalidDataException("Not a Supertonic file: this needs supertonic-3-orig.gguf.");
        var weights = new SupertonicWeights(file);
        _text = new(AudioCppEmbeddedFiles.Get(file, "onnx/unicode_indexer.json"));
        _duration = new(weights);
        _encoder = new(weights);
        _flow = new(weights);
        _vocoder = new(weights);
        foreach (string name in AudioCppEmbeddedFiles.Names(file).Where(n => n.StartsWith(VoiceFolder, StringComparison.Ordinal) && n.EndsWith(".json", StringComparison.Ordinal)))
            _voices[name[VoiceFolder.Length..^".json".Length]] = ReadVoice(AudioCppEmbeddedFiles.Get(file, name), name);
        if (_voices.Count == 0) throw new InvalidDataException("Supertonic: the file holds no voices.");
    }

    /// <summary>Loads <c>supertonic-3-orig.gguf</c>, or the one in a folder.</summary>
    public static SupertonicPipeline Load(string modelPath)
    {
        if (Directory.Exists(modelPath)) modelPath = Path.Combine(modelPath, "supertonic-3-orig.gguf");
        if (!File.Exists(modelPath)) throw new FileNotFoundException("Supertonic needs supertonic-3-orig.gguf.", modelPath);
        using var file = GgufModel.Open(modelPath);
        return new SupertonicPipeline(file);
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        string language = SupertonicText.Language(request.Language);
        var result = new AudioGenerationResult([.. Say(request, TtsStreamingHelper.SplitToFit(request.Text, piece => Fits(piece, language)), language, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One sentence at a time.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        string language = SupertonicText.Language(request.Language);
        var pieces = TtsStreamingHelper.Sentences(request.Text).SelectMany(sentence => TtsStreamingHelper.SplitToFit(sentence, piece => Fits(piece, language)));
        foreach (float[] samples in Say(request, pieces, language, ct))
        {
            yield return samples;
            await Task.Yield();
        }
    }

    private static bool Fits(string piece, string language) => piece.Length <= (language is "ko" or "ja" ? DensePieceLength : PieceLength);

    private IEnumerable<float[]> Say(AudioGenerationRequest request, IEnumerable<string> pieces, string language, CancellationToken ct)
    {
        var voice = FindVoice(request.Voice);
        var noise = new GaussianRandom(request.Seed ?? DefaultSeed);
        int steps = request.Steps ?? DefaultSteps;
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(request), steps, "Supertonic needs at least one step.");
        if (!(request.Speed > 0)) throw new ArgumentOutOfRangeException(nameof(request), request.Speed, "The speed must be above zero.");
        bool first = true;
        foreach (string piece in pieces.Select(SupertonicText.Tidy).Where(p => p.Any(char.IsLetterOrDigit)))
        {
            ct.ThrowIfCancellationRequested();
            if (!first) yield return new float[(int)(Pause * SupertonicVocoder.SampleRate)];
            first = false;
            yield return Speak(_text.Encode(piece, language), voice, noise, steps, UsualPace * request.Speed, request.Progress, ct);
        }
    }

    private float[] Speak(int[] ids, Voice voice, GaussianRandom noise, int steps, float pace, Action<int, int>? progress, CancellationToken ct)
    {
        int samples = (int)(_duration.Run(ids, voice.Pace) / pace * SupertonicVocoder.SampleRate), rows = Math.Max(1, (samples + SupertonicVocoder.SamplesPerRow - 1) / SupertonicVocoder.SamplesPerRow);
        float[] text = _encoder.Run(ids, voice.Style), latent = noise.NextArray(rows * SupertonicFlow.Latent);
        _flow.Run(latent, text, voice.Style, steps, done =>
        {
            ct.ThrowIfCancellationRequested();
            progress?.Invoke(done, steps);
        });
        return _vocoder.Decode(latent)[..samples];
    }

    /// <summary><c>af_heart</c> is what a request without a voice carries.</summary>
    private Voice FindVoice(string? name)
    {
        if (string.IsNullOrWhiteSpace(name) || name == "af_heart") return _voices.TryGetValue(UsualVoice, out var usual) ? usual : _voices.First().Value;
        return _voices.TryGetValue(name.Trim(), out var voice) ? voice : throw new ArgumentException($"Supertonic has no voice '{name}'. Its voices: {string.Join(", ", _voices.Keys)}.");
    }

    internal static Voice ReadVoice(byte[] json, string name)
    {
        using var file = JsonDocument.Parse(json);
        float[] Read(string part, int count)
        {
            var values = new List<float>(count);
            void Add(JsonElement at)
            {
                if (at.ValueKind == JsonValueKind.Array) foreach (var inner in at.EnumerateArray()) Add(inner);
                else values.Add(at.GetSingle());
            }
            Add(file.RootElement.GetProperty(part).GetProperty("data"));
            return values.Count == count ? [.. values] : throw new InvalidDataException($"Supertonic: {name} has {values.Count} values in {part} instead of {count}.");
        }
        return new(Read("style_ttl", SupertonicTextEncoder.StyleRows * SupertonicTextEncoder.Dim), Read("style_dp", SupertonicDuration.StyleSize));
    }

    public void Dispose() { }
}
