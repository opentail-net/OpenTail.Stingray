using System.Runtime.CompilerServices;
using OpenTail.Stingray.Audio.CosyVoice;

namespace OpenTail.Stingray.Audio.Chatterbox;

/// <summary>
/// The original Chatterbox by Resemble AI (MIT), multilingual version 3: 23 languages, 24 kHz. A text network of 500 million values writes speech
/// tokens, and CosyVoice 2's sound network, trained anew by Resemble, turns them into sound in ten guided steps. Chatterbox-Turbo
/// (<see cref="ChatterboxPipeline"/>) is its smaller and faster English relative.
/// </summary>
/// <remarks>The maker's own program adds an inaudible watermark (Perth) to what it says. This one does not.</remarks>
public sealed class ChatterboxMultilingualPipeline : ITextToSpeechPipeline
{
    /// <summary>The most text said in one go: the maker's own demo stops at 300 letters, and the tokens leave room for Chinese, where a character takes several.</summary>
    private const int LongestPiece = 300, MostTokens = 600, ShortestPiece = 20;
    private const int SpeechTokens = 6561, SoundSteps = 10, SamplesPerToken = 960;

    private readonly ChatterboxT3Weights _textWeights;
    private readonly ChatterboxTextModel _text;
    private readonly CosyVoiceFlowWeights _flow;
    private readonly CosyVoiceCfmDecoderWeights _cfm;
    private readonly CosyVoiceHiftWeights _vocoder;
    private readonly ChatterboxLetters _letters;
    private readonly ChatterboxVoice _voice;
    private readonly ReferenceCache<ChatterboxVoice> _copied = new();
    private readonly string _folder;

    public string Architecture => "Chatterbox-Multilingual";
    public int DefaultSampleRate => 24000;

    /// <summary>Feeling, guidance and sampling. The maker's values unless set.</summary>
    public ChatterboxOptions Options { get; init; } = new();

    private ChatterboxMultilingualPipeline(string folder, string textPath, string soundPath)
    {
        _folder = folder;
        _letters = new ChatterboxLetters(Path.Combine(folder, "grapheme_mtl_merged_expanded_v1.json"), Path.Combine(folder, "Cangjie5_TC.json"));
        _voice = ChatterboxVoice.Load(Path.Combine(folder, "conds.pt"));
        _textWeights = new ChatterboxT3Weights(textPath);
        _flow = new CosyVoiceFlowWeights(soundPath, "flow.");
        _cfm = new CosyVoiceCfmDecoderWeights(_flow);
        _vocoder = new CosyVoiceHiftWeights(soundPath, "mel2wav.");
        _text = new ChatterboxTextModel(_textWeights);
    }

    /// <summary>Loads the maker's folder, or the folder of the file that is named.</summary>
    /// <exception cref="FileNotFoundException">A part is missing; the message names it.</exception>
    public static ChatterboxMultilingualPipeline Load(string path)
    {
        string folder = Directory.Exists(path) ? path : Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".";
        string text = File.Exists(path) && Path.GetFileName(path).StartsWith("t3_", StringComparison.OrdinalIgnoreCase) ? path
            : First("t3_mtl23ls_v3.safetensors", "t3_mtl23ls_v2.safetensors");
        string sound = First("s3gen_v3.safetensors", "s3gen.safetensors");
        First("grapheme_mtl_merged_expanded_v1.json");
        First("conds.pt");
        return new ChatterboxMultilingualPipeline(folder, text, sound);

        string First(params string[] names) => names.Select(n => Path.Combine(folder, n)).FirstOrDefault(File.Exists)
            ?? throw new FileNotFoundException($"Chatterbox needs {string.Join(" or ", names)} in {folder}.");
    }

    /// <summary>Whether a path is this model (its folder, or its <c>t3_mtl23ls</c> file) and not Chatterbox-Turbo.</summary>
    public static bool IsModel(string path) => Directory.Exists(path)
        ? File.Exists(Path.Combine(path, "t3_mtl23ls_v3.safetensors")) || File.Exists(Path.Combine(path, "t3_mtl23ls_v2.safetensors"))
        : Path.GetFileName(path).StartsWith("t3_mtl23ls", StringComparison.OrdinalIgnoreCase);

    /// <summary>Loads whichever Chatterbox the path holds: the original, or Turbo.</summary>
    public static ITextToSpeechPipeline LoadEither(string path, IComputeBackend? backend = null) =>
        IsModel(path) ? Load(path) : ChatterboxPipeline.Load(path, backend: backend);

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var result = new AudioGenerationResult([.. Say(request, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>The sound piece by piece: each holds as many sentences as the model says well at once.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (float[] piece in Say(request, ct))
        {
            yield return piece;
            await Task.Yield();
        }
    }

    private IEnumerable<float[]> Say(AudioGenerationRequest request, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(request.Text)) yield break;
        string language = ChatterboxLetters.Language(request.Language);
        ChatterboxVoice voice = string.IsNullOrEmpty(request.ReferenceAudioPath) ? _voice : _copied.Get(request.ReferenceAudioPath, Copy);
        var rng = request.Seed is { } seed ? new Random(seed) : new Random();

        foreach (string piece in TtsStreamingHelper.SplitToFit(request.Text, t => t.Length <= LongestPiece && _letters.Encode(t, language).Count <= MostTokens))
            foreach (var speech in TtsStreamingHelper.SayWhole(piece, ShortestPiece, t => _text.Generate(voice, _letters.Encode(t, language), Options, rng, ct)))
            {
                ct.ThrowIfCancellationRequested();
                float[] sound = Sound(voice, speech, rng);
                if (sound.Length > 0) yield return sound;
            }
    }

    private ChatterboxVoice Copy(string clip)
    {
        string encoder = Path.Combine(_folder, "ve.safetensors");
        if (!File.Exists(encoder)) throw new FileNotFoundException($"To copy a voice, Chatterbox needs ve.safetensors in {_folder}.");
        return ChatterboxVoice.FromClip(clip, encoder, _flow.Loader);
    }

    private float[] Sound(ChatterboxVoice voice, List<int> speech, Random rng)
    {
        int[] tokens = [.. speech.Where(t => t < SpeechTokens)];
        if (tokens.Length == 0) return [];
        float[] sound = CosyVoiceSoundDecoder.Generate(_flow, _cfm, _vocoder, voice.SoundSpeaker, voice.SoundPrompt, voice.SoundPromptMel, tokens, SoundSteps, rng);
        ChatterboxDecoder.FadeIn(sound);
        return sound[..Math.Min(sound.Length, Math.Max(1, tokens.Length - 1) * SamplesPerToken)]; // the last token is 40 ms of noise, says the maker, who leaves it out too
    }

    public void Dispose()
    {
        _text.Dispose();
        _textWeights.Dispose();
        _flow.Dispose();
        _vocoder.Dispose();
    }
}
