namespace OpenTail.Stingray.Audio.Kokoro;

/// <summary>
/// End-to-end Text-to-Speech synthesis pipeline for Kokoro-82M.
/// </summary>
public sealed class KokoroPipeline : ITextToSpeechPipeline
{
    public string Architecture => "Kokoro-82M";
    public int DefaultSampleRate => 24000;

    private readonly KokoroPhonemizer _phonemizer;
    private readonly KokoroModel _model;

    public KokoroPipeline(KokoroModel? model = null, KokoroPhonemizer? phonemizer = null)
    {
        _model = model ?? new KokoroModel();
        _phonemizer = phonemizer ?? new KokoroPhonemizer();
    }

    /// <summary>
    /// A model made from Kokoro, as its makers publish it: a PyTorch file (<c>.pth</c>) with the voices in <c>voices/NAME.pt</c> beside it. Kale TTS 1 Base is one. Every voice can be named in a request.
    /// </summary>
    public static KokoroPipeline LoadPyTorch(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"Kokoro model file not found: {modelPath}", modelPath);
        string folder = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelPath))!, "voices");
        string[] files = Directory.Exists(folder) ? Directory.GetFiles(folder, "*.pt") : [];
        if (files.Length == 0) throw new FileNotFoundException($"No voices beside the model: '{folder}' has no .pt file. They are published in the same place as the model.", folder);
        var voices = new SortedDictionary<string, float[]>(StringComparer.OrdinalIgnoreCase);
        foreach (string file in files)
        {
            using var voice = TorchCheckpointReader.Open(file);
            voices[Path.GetFileNameWithoutExtension(file)] = voice.ReadF32(voice.Names.Single());
        }
        return new KokoroPipeline(KokoroModel.LoadPyTorch(modelPath)) { _voices = voices };
    }

    private SortedDictionary<string, float[]>? _voices;

    /// <summary>The voices of a model that was opened with all of them; empty for one opened with a single voice file.</summary>
    public IReadOnlyCollection<string> Voices => _voices is null ? [] : _voices.Keys;

    /// <summary>The voice of a request that names none: Kokoro's own default, or Kale's, or the first there is.</summary>
    private float[] Voice(string? name)
    {
        if (string.IsNullOrWhiteSpace(name) || name == "af_heart") return _voices!.GetValueOrDefault("af_heart") ?? _voices!.GetValueOrDefault("kenzie") ?? _voices!.First().Value;
        return _voices!.GetValueOrDefault(name.Trim()) ?? throw new ArgumentException($"There is no voice '{name}'. The voices beside the model: {string.Join(", ", _voices!.Keys)}.");
    }

    /// <summary>
    /// Synthesizes input text to 24kHz audio waveform samples.
    /// </summary>
    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Text))
        {
            return new AudioGenerationResult([], DefaultSampleRate);
        }

        // 1. Text to phonemes to token ids, in pieces the model can read
        var pieces = TtsStreamingHelper.SplitToFit(request.Text, piece => Tokens(piece).Length <= KokoroBertEncoder.MaxTokens);

        // 2. Get Speaker Style Vector. A real trained style vector loaded from a voice GGUF
        // (KokoroModel.Load(modelPath, voicePath)) always wins over KokoroVoices' procedural
        // placeholder presets -- those are seeded-random "calibrated initial style vectors", not
        // real speaker embeddings, and produce garbled/unintelligible speech if ever synthesized
        // against real model weights (the model itself was never trained against them).
        float[]? table = _voices is null ? null : Voice(request.Voice);
        float[] style = table is not null || _model.HasRealVoiceStyle ? [] : KokoroVoices.GetVoiceStyle(request.Voice);

        // 3. Model Forward Pass
        float[] Say(string piece)
        {
            int[] tokens = Tokens(piece);
            return _model.Forward(tokens, table is null ? style : KokoroWeights.StyleVector(table, tokens.Length - 2), request.Speed);
        }
        float[] samples = pieces.Count == 1 ? Say(pieces[0]) : [.. pieces.SelectMany(Say)];

        var result = new AudioGenerationResult(samples, DefaultSampleRate);

        if (!string.IsNullOrEmpty(request.OutputPath))
        {
            result.SaveWav(request.OutputPath);
        }

        return result;
    }

    private int[] Tokens(string text) => _phonemizer.Tokenize(_phonemizer.TextToPhonemes(text));

    /// <summary>
    /// Synthesizes text in streaming fashion, yielding clause/sentence audio waveforms as they are generated.
    /// </summary>
    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default)
        => TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    public void Dispose()
    {
        _model.Dispose();
    }
}
