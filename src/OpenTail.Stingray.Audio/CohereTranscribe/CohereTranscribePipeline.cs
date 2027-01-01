using System.Text.Json;

namespace OpenTail.Stingray.Audio.CohereTranscribe;

/// <summary>
/// Cohere Transcribe 2.0 speech recognition with word times, from the maker's checkpoint folder. Each piece of at most 35 seconds
/// is encoded, decoded greedily from the prompt, and its words are timed by the alignment head. Pieces are joined with a space.
/// </summary>
public sealed class CohereTranscribePipeline : ISpeechToTextPipeline
{
    /// <summary>Longest text the decoder writes for one piece, as the reference's default.</summary>
    private const int MaxTokensPerPiece = 512;
    private const int SampleRateValue = CohereTranscribeConfig.SampleRate;

    private readonly CohereTranscribeWeights _weights;
    private readonly CohereTokenizer _transcript;
    private readonly CohereTranscribeMel _mel = new();
    private readonly CohereTranscribeEncoder _encoder;
    private readonly CohereWordAligner _aligner;

    public string Architecture => "Cohere-Transcribe-2.0";
    public int SampleRate => SampleRateValue;

    private CohereTranscribePipeline(CohereTranscribeWeights weights, CohereTokenizer transcript, CohereWordAligner aligner)
    {
        _weights = weights;
        _transcript = transcript;
        _encoder = new CohereTranscribeEncoder(weights);
        _aligner = aligner;
    }

    /// <summary>The languages that the model was trained on.</summary>
    public static IReadOnlyList<string> Languages { get; } = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

    /// <summary>Whether <paramref name="path"/> is a folder with a Cohere Transcribe 2.0 checkpoint, or the <c>model.safetensors</c> in one.</summary>
    public static bool IsModel(string path)
    {
        string config = Path.Combine(FolderOf(path), "config.json");
        return File.Exists(config) && File.ReadAllText(config).Contains($"\"{CohereTranscribeConfig.ModelType}\"", StringComparison.Ordinal);
    }

    private static string FolderOf(string path) => File.Exists(path) ? Path.GetDirectoryName(Path.GetFullPath(path))! : path;

    /// <summary>Loads the checkpoint folder (or the folder of the <c>model.safetensors</c> that is given): <c>model.safetensors</c>, <c>config.json</c>, <c>tokenizer.json</c>, <c>alignment_tokenizer/tokenizer.json</c> and <c>processor_config.json</c>.</summary>
    public static CohereTranscribePipeline Load(string folder)
    {
        folder = FolderOf(folder);
        if (!Directory.Exists(folder)) throw new DirectoryNotFoundException($"Cohere Transcribe folder not found: {folder}");
        var weights = CohereTranscribeWeights.Load(folder);
        var transcript = CohereTokenizer.Load(Path.Combine(folder, "tokenizer.json"));
        var alignment = CohereTokenizer.Load(Path.Combine(folder, "alignment_tokenizer", "tokenizer.json"));
        var charsmap = new PrecompiledCharsmap(ReadCharsmap(Path.Combine(folder, "tokenizer.json")));
        using var processor = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "processor_config.json")));
        var p = processor.RootElement;
        var aligner = new CohereWordAligner(
            weights,
            transcript,
            alignment,
            charsmap,
            window: p.GetProperty("word_boundary_window_frames").GetInt32(),
            minDuration: p.GetProperty("word_boundary_min_duration_frames").GetInt32(),
            penalty: p.GetProperty("word_boundary_penalty").GetDouble());
        return new CohereTranscribePipeline(weights, transcript, aligner);
    }

    /// <summary>The precompiled charsmap of the normaliser, which the checkpoint stores base64-encoded inside its tokenizer.json.</summary>
    private static byte[] ReadCharsmap(string tokenizerPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(tokenizerPath));
        if (!doc.RootElement.TryGetProperty("normalizer", out var normalizer) || FindCharsmap(normalizer) is not { } encoded)
            throw new InvalidDataException("The tokenizer.json has no precompiled charsmap.");
        return Convert.FromBase64String(encoded);
    }

    private static string? FindCharsmap(JsonElement element)
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.Object:
                foreach (var prop in element.EnumerateObject())
                {
                    if (prop.Name == "precompiled_charsmap" && prop.Value.ValueKind == JsonValueKind.String) return prop.Value.GetString();
                    if (FindCharsmap(prop.Value) is { } found) return found;
                }
                return null;
            case JsonValueKind.Array:
                foreach (var item in element.EnumerateArray())
                    if (FindCharsmap(item) is { } found) return found;
                return null;
            default:
                return null;
        }
    }

    /// <summary>Transcribes 16 kHz (or any rate, resampled) audio into text, with word segments when timestamps are asked for.</summary>
    public SpeechToTextResult Transcribe(SpeechToTextRequest request)
    {
        var samples = request.AudioSamples;
        string named = request.Language is null or "auto" ? string.Empty : request.Language; // the model finds the language itself, and does not say which
        if (samples == null || samples.Length == 0)
            return new SpeechToTextResult(string.Empty, named, TimeSpan.Zero, []);

        float[] mono = request.SampleRate == SampleRateValue ? samples : AudioResampler.Resample(samples, request.SampleRate, SampleRateValue);
        var duration = TimeSpan.FromSeconds((double)mono.Length / SampleRateValue);
        if (named.Length > 0 && !Languages.Contains(named))
            throw new ArgumentException($"Cohere Transcribe does not know the language '{named}'. It knows {string.Join(", ", Languages)}.", nameof(request));

        int[] prompt = _transcript.Prompt(named, "verbatim");
        var chunks = CohereTranscribeChunking.Plan(mono);
        CohereTranscribeChunking.MergeShortTail(chunks);

        var texts = new List<string>();
        var segments = new List<SpeechSegment>();
        string language = named;
        for (int i = 0; i < chunks.Count; i++)
        {
            request.Cancellation.ThrowIfCancellationRequested();
            var (start, end) = chunks[i];
            var piece = mono.AsSpan(start, end - start);
            if (piece.Length < CohereTranscribeChunking.MinPieceSamples) continue;

            var (text, detected, words) = TranscribePiece(piece, prompt, named, request.EnableTimestamps);
            if (language.Length == 0 && detected.Length > 0) language = detected;
            if (text.Length > 0) texts.Add(text);
            foreach (var word in words)
            {
                double startSeconds = (start + word.StartSample) / (double)SampleRateValue;
                double endSeconds = (start + word.EndSample) / (double)SampleRateValue;
                segments.Add(new SpeechSegment
                {
                    Id = segments.Count,
                    Start = TimeSpan.FromSeconds(startSeconds),
                    End = TimeSpan.FromSeconds(endSeconds),
                    Text = word.Text,
                });
            }
            if (chunks.Count > 1) request.Progress?.Invoke(i + 1, chunks.Count);
            SpentMemory.Release();
        }

        return new SpeechToTextResult(string.Join(' ', texts), language, duration, segments);
    }

    /// <summary>One piece: its text, the language tag it named (if any), and its words with spans relative to the piece.</summary>
    private (string Text, string Language, IReadOnlyList<CohereWord> Words) TranscribePiece(ReadOnlySpan<float> piece, int[] prompt, string named, bool timestamps)
    {
        var features = _mel.Features(piece);
        int valid = CohereTranscribeMel.ValidFrames(piece.Length);
        var encoded = _encoder.Forward(features, valid);
        var decoder = new CohereTranscribeDecoder(_weights, encoded.Encoded, encoded.Frames, prompt.Length + MaxTokensPerPiece);

        string language = string.Empty;
        var textIds = new List<int>();
        foreach (int id in decoder.Greedy(prompt, MaxTokensPerPiece))
        {
            string token = _transcript.Piece(id);
            if (!token.StartsWith("<|", StringComparison.Ordinal))
            {
                textIds.Add(id);
                continue;
            }
            string code = token.Length >= 4 ? token[2..^2] : string.Empty;
            if (named.Length == 0 && IsLanguageTag(code)) language = code;
        }
        string text = _transcript.Decode(textIds).Trim();
        if (!timestamps || text.Length == 0) return (text, language, []);

        var ctc = _aligner.CtcLogits(encoded.TimestampStates, encoded.Frames);
        var boundaries = _aligner.BoundaryLogits(encoded.BoundaryStates, encoded.Frames, features, valid);
        var alignment = _aligner.Align(text, named.Length > 0 ? named : language, ctc, encoded.Frames, boundaries, valid);
        return (text, language, alignment.Words);
    }

    private static bool IsLanguageTag(string code) => code.Length is 2 or 3 && code.All(char.IsAsciiLetterLower);

    /// <summary>Streams audio through the windowed adapter that the other speech pipelines share.</summary>
    public IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(
        IAsyncEnumerable<ReadOnlyMemory<float>> audioStream,
        SpeechToTextRequest baseRequest,
        CancellationToken ct = default) =>
        SpeechStreamWindows.TranscribeAsync(this, audioStream, baseRequest, windowSeconds: 2, ct);

    public void Dispose()
    {
    }
}
