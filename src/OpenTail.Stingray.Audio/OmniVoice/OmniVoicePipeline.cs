using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Audio.OmniVoice;

/// <summary>
/// OmniVoice text-to-speech as one <see cref="ITextToSpeechPipeline"/> (features plan 8.x: a popular checkpoint that had its parts but no
/// entry point). The checkpoint folder holds <c>model.safetensors</c> (the masked-token language model), <c>audio_tokenizer/</c> (the codec
/// that turns tokens into a 24 kHz waveform), and <c>tokenizer.json</c>. Generation follows the reference prompt template: a language
/// field and an instruction field (the caption, set from <see cref="AudioGenerationRequest.Instructions"/>), then the text.
/// <para>
/// Known approximations, recorded in the plan: the duration is estimated from the text length (about 14 characters per second, divided
/// by <see cref="AudioGenerationRequest.Speed"/>), because the reference's duration rule is not ported; the language is always
/// "None"; and voice cloning from a reference clip is not wired yet.
/// </para>
/// </summary>
public sealed class OmniVoicePipeline : ITextToSpeechPipeline
{
    /// <summary>The codec's output rate.</summary>
    public const int SampleRate = 24000;

    /// <summary>The token rate of the codec: frames per second of audio.</summary>
    public const int FramesPerSecond = 25;

    /// <summary>Characters per second of speech used for the duration estimate (see the class note).</summary>
    public const double CharactersPerSecond = 14.0;

    /// <summary>The reference's default number of masked-generation steps.</summary>
    public const int DefaultSteps = 32;

    /// <summary>The seed used when the request gives none (the value the reference debug run used).</summary>
    public const int DefaultSeed = 21;

    private readonly OmniVoiceMaskGitWeights _maskGit;
    private readonly OmniVoiceAcousticDecoderWeights _decoder;
    private readonly GgufTokenizer _tokenizer;
    private readonly IDisposable[] _owned;

    private OmniVoicePipeline(
        OmniVoiceMaskGitWeights maskGit,
        OmniVoiceAcousticDecoderWeights decoder,
        GgufTokenizer tokenizer,
        IDisposable[] owned)
    {
        _maskGit = maskGit;
        _decoder = decoder;
        _tokenizer = tokenizer;
        _owned = owned;
    }

    public string Architecture => "OmniVoice";
    public int DefaultSampleRate => SampleRate;

    /// <summary>Loads the checkpoint folder. Throws <see cref="FileNotFoundException"/> when a required file is missing.</summary>
    public static OmniVoicePipeline Load(string packageDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(packageDirectory);
        string model = Path.Combine(packageDirectory, "model.safetensors");
        string codec = Path.Combine(packageDirectory, "audio_tokenizer", "model.safetensors");
        if (!File.Exists(model))
            throw new FileNotFoundException("OmniVoice model.safetensors not found in the checkpoint folder.", model);
        if (!File.Exists(codec))
            throw new FileNotFoundException("OmniVoice audio_tokenizer/model.safetensors not found in the checkpoint folder.", codec);

        HuggingFaceTokenizerSource.Result tokenizerResult = HuggingFaceTokenizerSource.Load(packageDirectory);
        if (tokenizerResult.Source is null)
            throw new InvalidDataException("OmniVoice tokenizer.json could not be read: " + string.Join("; ", tokenizerResult.Rejections));
        GgufTokenizer tokenizer = GgufTokenizer.FromSource(tokenizerResult.Source);

        SafetensorsLoader loader = SafetensorsLoader.Open(model);
        OmniVoiceMaskGitWeights maskGit = OmniVoiceMaskGitWeights.Load(loader.ReadF32);
        SafetensorsLoader codecLoader = SafetensorsLoader.Open(codec);
        var decoder = new OmniVoiceAcousticDecoderWeights(codecLoader);
        return new OmniVoicePipeline(maskGit, decoder, tokenizer, [loader, codecLoader]);
    }

    /// <summary>The duration the text is given, in seconds, before the speed factor: the text length over the speaking rate, at least one second.</summary>
    public static double EstimateSeconds(string text) => Math.Max(1.0, text.Length / CharactersPerSecond);

    /// <summary>Synthesizes one request. The instruction field is <see cref="AudioGenerationRequest.Instructions"/>, or "None".</summary>
    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Text))
            return new AudioGenerationResult([], SampleRate);

        string instruct = string.IsNullOrWhiteSpace(request.Instructions) ? "None" : request.Instructions.Trim();
        string styleText = $"<|lang_start|>None<|lang_end|><|instruct_start|>{instruct}<|instruct_end|>";
        string wrappedText = $"<|text_start|>{request.Text}<|text_end|>";
        int[] styleIds = [.. _tokenizer.Encode(styleText)];
        int[] textIds = [.. _tokenizer.Encode(wrappedText)];

        double speed = request.Speed > 0 ? request.Speed : 1.0;
        int targetFrames = Math.Max(1, (int)Math.Round(EstimateSeconds(request.Text) / speed * FramesPerSecond));

        int[] flat = OmniVoiceMaskGitGenerator.Generate(_maskGit, styleIds, textIds, referenceAudioTokens: null, targetFrames,
            new OmniVoiceMaskGitGenerator.Options(numInferenceSteps: DefaultSteps), new Random(request.Seed ?? DefaultSeed));

        int codebooks = OmniVoiceMaskGitWeights.NumCodebooks;
        var codes = new int[targetFrames][];
        for (int f = 0; f < targetFrames; f++)
        {
            codes[f] = new int[codebooks];
            Array.Copy(flat, f * codebooks, codes[f], 0, codebooks);
        }

        float[] waveform = OmniVoiceAcousticDecoder.Decode(_decoder, codes);
        var result = new AudioGenerationResult(waveform, SampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath))
            result.SaveWav(request.OutputPath);
        return result;
    }

    public IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, CancellationToken ct = default) =>
        TtsStreamingHelper.SplitAndGenerateAsync(request, Generate, ct);

    public void Dispose()
    {
        foreach (IDisposable owned in _owned) owned.Dispose();
    }
}
