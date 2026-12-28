using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.NeuTts;

/// <summary>
/// NeuTTS 2E as one <see cref="ITextToSpeechPipeline"/>, from the one packed GGUF file. English, 24 kHz, with speakers that are built in and a mood for each request. The voice is
/// a speaker's name, a mood, or both (<c>paul happy</c>); <see cref="AudioGenerationRequest.Instructions"/> can name the mood too. Sampling and limits follow audio.cpp's
/// <c>neutts/session.cpp</c> and <c>ar.cpp</c>, except that a text is cut into pieces that fit the model's 2,048 tokens: the reference cuts at 600 characters, which do not.
/// </summary>
public sealed class NeuTtsPipeline : ITextToSpeechPipeline
{
    public const string DefaultSpeaker = "emily", NoMood = "neutral";
    public const int DefaultSeed = 1234;

    /// <summary>The first four are the model's own; the others come with the file, from earlier models of the same makers.</summary>
    public static readonly string[] Speakers = ["emily", "paul", "sophie", "steven", "dave", "greta", "jo", "juliette", "mateo"];
    public static readonly string[] Moods = ["neutral", "angry", "disgusted", "fearful", "happy", "sad", "surprised"];

    /// <summary>Tokens the model takes, the speaker's sample and the speech included.</summary>
    internal const int Context = 2048;
    /// <summary>50 tokens are a second of speech, in which slow speech says 11 characters or so.</summary>
    internal const double TokensPerCharacter = 4.5;
    /// <summary>A piece is not cut any smaller when its speech does not end.</summary>
    private const int ShortestPiece = 40;
    private const int MinTokens = 50, TokensPerSecond = 50;
    /// <summary>A piece whose speech does not end is drawn again this many times at most.</summary>
    private const int Draws = 3;
    private static readonly SamplingParams Sampling = new() { Temperature = 1f, TopK = 50 };

    private readonly GgufModel _model;
    private readonly AudioCppPackedTensorSource _source;
    private readonly CpuBackend _backend = new();
    private readonly NeuTtsBackboneTensorSource _weights;
    private readonly ForwardPass _language;
    private readonly NeuTtsAudioDecoderWeights _decoder;
    private readonly TokenizerSource _tokens;
    private readonly GgufTokenizer _tokenizer;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly Dictionary<string, (string Text, int[] Codes)> _speakers = [];

    public string Architecture => "NeuTTS-2E";
    public int DefaultSampleRate => NeuTtsAudioDecoderWeights.SampleRate;

    private NeuTtsPipeline(GgufModel model)
    {
        _model = model;
        _source = new AudioCppPackedTensorSource(model);
        byte[] json = AudioCppEmbeddedFiles.Get(model, "tokenizer.json");
        var read = HuggingFaceTokenizerSource.FromJson(json);
        _tokens = read.Source ?? throw new InvalidDataException($"NeuTTS tokenizer: {string.Join("; ", read.Rejections)}");
        _tokenizer = GgufTokenizer.FromSource(_tokens);
        _addedTokens = NeuTtsPromptBuilder.LoadAddedTokenIds(json);
        _weights = new NeuTtsBackboneTensorSource(_source, speechOnly: true);
        _language = new ForwardPass(_weights, _backend, ArchitectureModelResolver.ResolveHyperparams(_weights.Metadata), Context) { PromptsInFloat = true };
        _decoder = NeuTtsAudioDecoderWeights.Load(_source.GetTensor);
    }

    /// <summary>Loads the packed GGUF (audio.cpp's <c>neutts-2e-orig.gguf</c>).</summary>
    public static NeuTtsPipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("NeuTTS checkpoint not found.", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new NeuTtsPipeline(model); }
        catch { model.Dispose(); throw; }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var (speaker, mood) = ParseVoice(request.Voice, request.Instructions);
        var pieces = TtsStreamingHelper.SplitToFit(request.Text, text => Fits(speaker, mood, text));
        var result = new AudioGenerationResult([.. Say(pieces, speaker, mood, request.Seed, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One sentence at a time.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        var (speaker, mood) = ParseVoice(request.Voice, request.Instructions);
        var pieces = TtsStreamingHelper.Sentences(request.Text).SelectMany(sentence => TtsStreamingHelper.SplitToFit(sentence, text => Fits(speaker, mood, text)));
        foreach (float[] samples in Say(pieces, speaker, mood, request.Seed, ct))
        {
            yield return samples;
            await Task.Yield();
        }
    }

    /// <summary>
    /// The speaker and the mood that a request names. Words may stand in any order with spaces, commas, slashes or hyphens between them. Nothing, and the request default <c>af_heart</c>
    /// (a Kokoro name), mean <see cref="DefaultSpeaker"/> without a mood.
    /// </summary>
    internal static (string Speaker, string Mood) ParseVoice(string? voice, string? instructions)
    {
        string? speaker = null, mood = null;
        string named = voice is null or "af_heart" ? "" : voice;
        foreach (string word in $"{named} {instructions}".Split([' ', ',', '/', '-', '.'], StringSplitOptions.RemoveEmptyEntries).Select(w => w.ToLowerInvariant()))
        {
            if (speaker is null && Speakers.Contains(word)) speaker = word;
            else if (mood is null && Moods.Contains(word)) mood = word;
            else throw new ArgumentException($"NeuTTS does not know the voice '{$"{named} {instructions}".Trim()}'. Name a speaker ({string.Join(", ", Speakers)}), a mood ({string.Join(", ", Moods)}), or both.");
        }
        return (speaker ?? DefaultSpeaker, mood ?? NoMood);
    }

    private IEnumerable<float[]> Say(IEnumerable<string> pieces, string speaker, string mood, int? seed, CancellationToken ct)
    {
        var rng = new Random(seed ?? DefaultSeed);
        foreach (string piece in pieces.Where(p => !string.IsNullOrWhiteSpace(p)))
            foreach (int[] codes in TtsStreamingHelper.SayWhole(piece, ShortestPiece, text => Speak(text, speaker, mood, rng, ct)))
                if (codes.Length > 0) yield return SpeechLevel.Trim(NeuTtsAudioDecoder.Decode(_decoder, codes), DefaultSampleRate); // the model waits up to 1.7 s and often stops on the last sound
    }

    /// <summary>
    /// The speech of one piece, and whether it ended. Speech far longer than its text has gone wrong (one take in 68 was 25 s of "ooooo", 2026-12-28), so it is stopped and drawn again.
    /// </summary>
    private (int[] Codes, bool Ended) Speak(string piece, string speaker, string mood, Random rng, CancellationToken ct)
    {
        var prompt = Prompt(speaker, mood, piece);
        int room = Context - prompt.TokenIds.Length;
        if (room <= MinTokens) throw new ArgumentException("A part of the text without a space is too long for NeuTTS.");
        var options = new NeuTtsGenerationOptions { MaxNewTokens = SpeechLength.MaxSteps(EnglishNumbers.WriteOut(piece), TokensPerSecond, room), MinTokens = MinTokens, Sampling = Sampling, Rng = rng };
        (int[] Codes, bool Ended) speech = default;
        for (int draw = 0; draw < Draws && !speech.Ended; draw++)
        {
            ct.ThrowIfCancellationRequested();
            _language.ResetCache();
            speech = NeuTtsGenerator.GenerateSpeechCodes(_language, prompt, options);
        }
        return speech;
    }

    private bool Fits(string speaker, string mood, string text) => Prompt(speaker, mood, text).TokenIds.Length + EnglishNumbers.WriteOut(text).Length * TokensPerCharacter <= Context;

    private NeuTtsPrompt Prompt(string speaker, string mood, string text)
    {
        text = EnglishNumbers.WriteOut(text); // the model leaves digits out
        if (!_speakers.TryGetValue(speaker, out var sample))
            _speakers[speaker] = sample = (Encoding.UTF8.GetString(AudioCppEmbeddedFiles.Get(_model, $"samples/{speaker}.txt")).Trim(), MemoryMarshal.Cast<byte, int>(_source.GetRawBytes($"speaker_prompts/{speaker}", DType.Int32)).ToArray());
        return NeuTtsPromptBuilder.Build(_tokenizer, _tokens, _addedTokens, sample.Text, text, sample.Codes, mood, Moods);
    }

    public void Dispose()
    {
        _language.Dispose();
        _weights.Dispose();
        _backend.Dispose();
        _model.Dispose();
    }
}
