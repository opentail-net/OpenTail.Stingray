using System.Runtime.CompilerServices;
using OpenTail.Stingray.Audio.OmniVoice;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.HiggsAudio;

/// <summary>
/// Higgs Audio v3 TTS 4B as one <see cref="ITextToSpeechPipeline"/>, from the one packed GGUF file (5.1 GB). 24 kHz. The voice is the model's own choice for each seed, or copies a clip
/// (<see cref="AudioGenerationRequest.ReferenceAudioPath"/>, with or without its transcript). A manner of speaking (<see cref="Manners"/>) holds for the whole text; the makers' tags may
/// also stand in the text itself: <c>&lt;|emotion:elation|&gt;</c> before a sentence, <c>&lt;|prosody:pause|&gt;</c> and <c>&lt;|sfx:laughter|&gt;Haha</c> inside one. Sampling and limits
/// follow audio.cpp's <c>higgs_audio_tts/session.cpp</c>. The reference lets the model choose a new voice for every 1,024 characters; here a longer text goes on in the voice of its first
/// piece.
/// </summary>
public sealed class HiggsPipeline : ITextToSpeechPipeline
{
    public const int DefaultSeed = 1234;

    /// <summary>What a request may ask for by name, and the tag that asks the model: the makers' tags that colour a whole sentence.</summary>
    public static readonly IReadOnlyDictionary<string, string> Manners = new Dictionary<string, string>(
    [
        .. Tags("emotion", "affection amusement anger arousal awe bitterness confusion contemplation contentment determination disgust elation enthusiasm fear helplessness longing pride relief sadness shame surprise"),
        .. Tags("style", "singing shouting whispering"),
        .. Tags("prosody", "speed_very_slow speed_slow speed_fast speed_very_fast pitch_low pitch_high expressive_high expressive_low"),
    ]);

    internal const int PieceLength = 1024;
    private const int ShortestPiece = 40;
    private const int MaxFrames = 2048, FramesPerSecond = 25;
    /// <summary>Room for a prompt with a clip of a minute, and the longest speech.</summary>
    private const int Context = 4096;
    /// <summary>What later pieces copy of the first one: 10 s, as much as the voice needs.</summary>
    private const int VoiceFrames = 10 * FramesPerSecond;
    private static readonly SamplingParams Sampling = new() { Temperature = 0.8f, TopP = 0.8f, TopK = 30 };

    private readonly GgufModel _model;
    private readonly AudioCppPackedTensorSource _source;
    private readonly CpuBackend _backend = new();
    private readonly HiggsLlmTensorSource _weights;
    private readonly ForwardPass _language;
    private readonly HiggsTtsTextTokenizer _tokenizer;
    private readonly HiggsCodecDecoderWeights _codec;
    /// <summary>The voice that the language model has read last. Going on in it saves reading it again.</summary>
    private HiggsVoice? _inMemory;
    private (OmniVoiceAcousticEncoderWeights Acoustic, OmniVoiceSemanticWeights Semantic, HiggsSemanticPostEncoder.Weights After)? _ear;

    public string Architecture => "Higgs-Audio-v3-TTS";
    public int DefaultSampleRate => HiggsCodecDecoderWeights.OutputSampleRate;

    private HiggsPipeline(GgufModel model)
    {
        _model = model;
        _source = new AudioCppPackedTensorSource(model);
        _tokenizer = HiggsTtsTextTokenizer.LoadFromPackedGguf(model);
        _weights = new HiggsLlmTensorSource(_source, scoresCodes: true);
        _language = new ForwardPass(_weights, _backend, ArchitectureModelResolver.ResolveHyperparams(_weights.Metadata), Context);
        _codec = HiggsCodecDecoderWeights.Load(_source.GetTensor);
    }

    /// <summary>Loads the packed GGUF (audio.cpp's <c>higgs-audio-v3-tts-4b-q8_0.gguf</c>).</summary>
    public static HiggsPipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("Higgs Audio checkpoint not found.", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new HiggsPipeline(model); }
        catch { model.Dispose(); throw; }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var pieces = TtsStreamingHelper.SplitToFit(request.Text, piece => piece.Length <= PieceLength);
        var result = new AudioGenerationResult([.. Say(request, pieces, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>One sentence at a time, all in the voice of the first.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        var pieces = TtsStreamingHelper.Sentences(request.Text).SelectMany(sentence => TtsStreamingHelper.SplitToFit(sentence, piece => piece.Length <= PieceLength));
        foreach (float[] samples in Say(request, pieces, ct))
        {
            yield return samples;
            await Task.Yield();
        }
    }

    private IEnumerable<float[]> Say(AudioGenerationRequest request, IEnumerable<string> pieces, CancellationToken ct)
    {
        string manner = Manner(request.Voice, request.Instructions);
        var rng = new Random(request.Seed ?? DefaultSeed);
        HiggsVoice? voice = string.IsNullOrEmpty(request.ReferenceAudioPath) ? null : new HiggsVoice(ReadClip(request.ReferenceAudioPath), request.ReferenceText?.Trim() ?? "");
        foreach (string piece in pieces.Where(p => !string.IsNullOrWhiteSpace(p)))
            foreach (int[][] frames in TtsStreamingHelper.SayWhole(piece, ShortestPiece, text => Speak(text, manner, voice, rng, ct)))
            {
                voice ??= new HiggsVoice(frames[..Math.Min(frames.Length, VoiceFrames)], "");
                yield return HiggsCodecDecoder.DecodeWhole(_codec, frames);
            }
    }

    private (int[][] Frames, bool Ended) Speak(string piece, string manner, HiggsVoice? voice, Random rng, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        string text = manner.Length == 0 ? piece : string.Join(' ', TtsStreamingHelper.Sentences(piece).Select(sentence => manner + sentence));
        int most = Math.Min(MaxFrames, 4 * FramesPerSecond + 4 * piece.Length); // slow speech takes 3 frames for a character
        var before = _inMemory;
        _inMemory = null; // until the model has read it
        var said = HiggsGenerator.Speak(_language, _weights, _tokenizer, text, voice, before, most, Sampling, rng);
        _inMemory = voice;
        return said;
    }

    /// <summary>The tags for the manner of speaking that a request names, in its voice or its instructions. The request default <c>af_heart</c> (a Kokoro name) asks for none.</summary>
    internal static string Manner(string? voice, string? instructions)
    {
        string named = $"{(voice is "af_heart" ? "" : voice)} {instructions}".Trim();
        return string.Concat(named.Split([' ', ',', '.'], StringSplitOptions.RemoveEmptyEntries).Select(word => Manners.TryGetValue(word.ToLowerInvariant(), out string? tag) ? tag
            : throw new ArgumentException($"Higgs Audio has no named voices, and does not know '{word}'. It knows these manners of speaking: {string.Join(", ", Manners.Keys)}.")));
    }

    private static IEnumerable<KeyValuePair<string, string>> Tags(string kind, string names) => names.Split(' ').Select(name => KeyValuePair.Create(name, $"<|{kind}:{name}|>"));

    /// <summary>The clip to copy, as codes, [frame][codebook].</summary>
    private int[][] ReadClip(string path)
    {
        const string codec = "tied.embedding.modality_embeddings.0.model.";
        var (samples, rate, channels) = WavReader.ReadWav(path);
        float[] mono = channels == 1 ? samples : AudioDownmixer.DownmixToMono(samples, channels);
        if (mono.Length == 0) throw new ArgumentException("The reference clip holds no sound.");
        _ear ??= (new OmniVoiceAcousticEncoderWeights(name => _source.GetTensor(codec + name)), new OmniVoiceSemanticWeights(name => _source.GetTensor(codec + name)),
            HiggsSemanticPostEncoder.Weights.Load(_source.GetTensor, codec));
        var (acoustic, semantic, after) = _ear.Value;
        return HiggsCodecEncoder.EncodeClip(acoustic, semantic, after, _codec, mono, rate);
    }

    public void Dispose()
    {
        _language.Dispose();
        _backend.Dispose();
        _weights.Dispose();
        _model.Dispose();
    }
}
