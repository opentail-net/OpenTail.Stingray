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
        float[] style = _model.HasRealVoiceStyle ? [] : KokoroVoices.GetVoiceStyle(request.Voice);

        // 3. Model Forward Pass
        float[] samples = pieces.Count == 1
            ? _model.Forward(Tokens(pieces[0]), style, request.Speed)
            : [.. pieces.SelectMany(piece => _model.Forward(Tokens(piece), style, request.Speed))];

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
