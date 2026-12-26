using System.Runtime.CompilerServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.MossTts;

/// <summary>
/// MOSS-TTS-Nano as one <see cref="ITextToSpeechPipeline"/>, from the one packed GGUF file (193 MB). 48 kHz. The voice is the model's own choice for each seed, or copies a clip
/// (<see cref="AudioGenerationRequest.ReferenceAudioPath"/>, no transcript needed). Sampling and limits follow audio.cpp's <c>moss_tts_nano/session.cpp</c>. The reference lets the model
/// choose a new voice for every 256 characters; here a longer text goes on in the voice of its first piece.
/// </summary>
public sealed class MossTtsPipeline : ITextToSpeechPipeline
{
    public const int DefaultSeed = 1234;

    /// <summary>Characters said in one go, and the frames (0.08 s each) that a piece may take, 24 s in all. A piece that has not ended by then is said again in two halves.</summary>
    internal const int PieceLength = 256, MaxFrames = 300;
    private const int ShortestPiece = 40;
    /// <summary>What later pieces copy of the first one: 10 s, as much as the voice needs.</summary>
    private const int VoiceFrames = 125;
    private static readonly SamplingParams Sampling = new() { Temperature = 1.7f, TopP = 0.8f, TopK = 25 };

    private readonly GgufModel _model;
    private readonly SentencePieceBpeTokenizer _tokenizer;
    private readonly MossTtsGlobalTransformerWeights _global;
    private readonly MossTtsLocalTransformerWeights _local;
    private readonly MossTtsAudioCodecQuantizerWeights _quantizer;
    private readonly MossTtsAudioCodecDecoderWeights _decoder;
    private readonly AudioCppPackedTensorSource _source;
    private MossTtsAudioCodecEncoderWeights? _encoder;

    public string Architecture => "MOSS-TTS-Nano";
    public int DefaultSampleRate => MossTtsAudioCodecDecoderWeights.SamplingRate;

    private MossTtsPipeline(GgufModel model)
    {
        _model = model;
        _source = new AudioCppPackedTensorSource(model);
        _tokenizer = SentencePieceBpeTokenizer.FromModelBytes(AudioCppEmbeddedFiles.Get(model, "tokenizer.model"));
        _global = new MossTtsGlobalTransformerWeights(_source);
        _local = new MossTtsLocalTransformerWeights(_source);
        _quantizer = new MossTtsAudioCodecQuantizerWeights(_source);
        _decoder = new MossTtsAudioCodecDecoderWeights(_source);
    }

    /// <summary>Loads the packed GGUF (audio.cpp's <c>moss-tts-nano-100m-q8_0.gguf</c>).</summary>
    public static MossTtsPipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("MOSS-TTS-Nano checkpoint not found.", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new MossTtsPipeline(model); }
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
        var rng = new Random(request.Seed ?? DefaultSeed);
        int[][]? voice = string.IsNullOrEmpty(request.ReferenceAudioPath) ? null : ReadClip(request.ReferenceAudioPath);
        foreach (string piece in pieces.Where(p => !string.IsNullOrWhiteSpace(p)))
            foreach (int[][] codes in Speak(piece, () => voice, rng, ct))
            {
                voice ??= [.. codes.Select(book => book[..Math.Min(book.Length, VoiceFrames)])];
                var sound = MossTtsAudioCodecDecoder.Decode(_quantizer, _decoder, codes);
                yield return [.. sound.Left.Zip(sound.Right, (left, right) => (left + right) / 2)];
            }
    }

    /// <summary>The speech of one piece as codes, [codebook][frame].</summary>
    private IEnumerable<int[][]> Speak(string piece, Func<int[][]?> voice, Random rng, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var prompt = voice() is { } copied ? MossTtsPromptBuilder.BuildVoiceClonePrompt(_tokenizer, piece, copied) : MossTtsPromptBuilder.BuildZeroShotPrompt(_tokenizer, piece);
        var said = MossTtsGenerator.Generate(_global, _local, prompt, MossTtsGlobalTransformerWeights.NumCodebooks, MaxFrames, Sampling, rng);
        if (!said.HitMaxNewFrames || piece.Length < ShortestPiece)
            return [[.. Enumerable.Range(0, said.Codebooks).Select(q => Enumerable.Range(0, said.Frames).Select(f => said.TokenIds[f * said.Codebooks + q]).ToArray())]];
        return TtsStreamingHelper.SplitToFit(piece, text => text.Length <= piece.Length / 2 + 1).SelectMany(half => Speak(half, voice, rng, ct));
    }

    /// <summary>The clip to copy, as codes. Its two channels stay apart, and a mono clip fills both.</summary>
    private int[][] ReadClip(string path)
    {
        var (samples, rate, channels) = WavReader.ReadWav(path);
        if (samples.Length < channels) throw new ArgumentException("The reference clip holds no sound.");
        float[] Channel(int c) => AudioResampler.Resample(channels == 1 ? samples : [.. Enumerable.Range(0, samples.Length / channels).Select(i => samples[i * channels + c])], rate, DefaultSampleRate);
        float[] left = Channel(0), right = channels == 1 ? left : Channel(1);
        if (left.Length < MossTtsAudioCodecDecoderWeights.SamplesPerFrame) throw new ArgumentException("The reference clip is too short: MOSS-TTS-Nano needs a few seconds of speech.");
        _encoder ??= new MossTtsAudioCodecEncoderWeights(_source);
        return MossTtsAudioCodecEncoder.Encode(_encoder, _quantizer, new MossTtsAudioInput(left, right));
    }

    public void Dispose() => _model.Dispose();
}
