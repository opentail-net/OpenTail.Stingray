using System.Runtime.CompilerServices;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.VibeVoice;

/// <summary>
/// VibeVoice (1.5B or 7B) as one <see cref="ITextToSpeechPipeline"/>, from the one packed GGUF file. 24 kHz, English and Chinese. It says a conversation of up to four speakers in one go:
/// <c>Speaker 1: Hello.</c> on a line, <c>Speaker 2: Hi!</c> on the next. A text without speakers has one. The voices are the built-in ones (<see cref="VibeVoiceSpeaker"/>), or copy a clip
/// each (<see cref="AudioGenerationRequest.ReferenceAudioPath"/>, several paths separated by a semicolon, no transcript needed). Limits follow audio.cpp's <c>vibevoice/session.cpp</c>.
/// </summary>
public sealed class VibeVoicePipeline : ITextToSpeechPipeline
{
    public const int DefaultSeed = 1234, MaxSpeakers = 4;
    /// <summary>
    /// Steps of the noise model for each 0.13 s. The makers' demo and transformers take 10; the 20 in the checkpoint's own settings sound no better on the 7B (4.53 against 4.53 and 4.36
    /// against 4.37 of 5 for naturalness, 2026-12-27) and take twice as long.
    /// </summary>
    public const int DefaultSteps = 10;

    private const float Guidance = 1.3f;
    /// <summary>A step for every token of the prompt, twice: more is a model that does not end.</summary>
    private const int StepsPerPromptToken = 2;
    private const int Context = 32768;
    private const int LongestClip = 30 * VibeVoiceTtsWeights.SampleRate;
    private const int StreamedFrames = 4;

    private readonly GgufModel _model;
    private readonly CpuBackend _backend = new();
    private readonly GgufTokenizer _tokenizer;
    private readonly VibeVoiceTtsWeights _weights;
    private readonly ForwardPass _positive, _negative;
    private readonly int _context;

    public string Architecture => "VibeVoice";
    public int DefaultSampleRate => VibeVoiceTtsWeights.SampleRate;

    private VibeVoicePipeline(GgufModel model)
    {
        _model = model;
        var read = HuggingFaceTokenizerSource.FromJson(AudioCppEmbeddedFiles.Get(model, "tokenizer.json"));
        _tokenizer = GgufTokenizer.FromSource(read.Source ?? throw new InvalidDataException($"VibeVoice's tokenizer cannot be read: {string.Join("; ", read.Rejections)}"));
        _weights = new VibeVoiceTtsWeights(model);
        _context = Math.Min(Context, _weights.MaxPositions);
        var hp = ArchitectureModelResolver.ResolveHyperparams(_weights.Language.Metadata);
        _positive = new ForwardPass(_weights.Language, _backend, hp, _context) { PromptsInFloat = true };
        _negative = new ForwardPass(_weights.Language, _backend, hp, _context) { SkipOutputProjection = true }; // only its states are read
    }

    /// <summary>Loads the packed GGUF (audio.cpp's <c>vibevoice-1.5b-q8_0.gguf</c> or <c>vibevoice-7b-q8_0.gguf</c>).</summary>
    public static VibeVoicePipeline Load(string modelPath)
    {
        if (!File.Exists(modelPath)) throw new FileNotFoundException("VibeVoice checkpoint not found.", modelPath);
        var model = GgufModel.Open(modelPath);
        try { return new VibeVoicePipeline(model); }
        catch { model.Dispose(); throw; }
    }

    public AudioGenerationResult Generate(AudioGenerationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var result = new AudioGenerationResult([.. Say(request, default).SelectMany(s => s)], DefaultSampleRate);
        if (!string.IsNullOrEmpty(request.OutputPath)) result.SaveWav(request.OutputPath);
        return result;
    }

    /// <summary>The sound as it is made, half a second at a time.</summary>
    public async IAsyncEnumerable<float[]> GenerateStreamAsync(AudioGenerationRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (float[][] frames in Say(request, ct).Chunk(StreamedFrames))
        {
            yield return [.. frames.SelectMany(s => s)];
            await Task.Yield();
        }
    }

    private IEnumerable<float[]> Say(AudioGenerationRequest request, CancellationToken ct)
    {
        var script = VibeVoiceTtsPromptBuilder.ParseScript(request.Text.Replace('’', '\''));
        if (script.Count == 0) yield break;
        string[] paths = Clips(request.ReferenceAudioPath);
        int speakers = script.Max(line => line.Speaker) + 1;
        if (Math.Max(speakers, paths.Length) > MaxSpeakers) throw new ArgumentException($"VibeVoice speaks with up to {MaxSpeakers} voices, not {Math.Max(speakers, paths.Length)}.");

        var rng = new Random(request.Seed ?? DefaultSeed);
        VibeVoiceSpeaker?[] builtIn = VibeVoiceSpeaker.Choose(request.Voice, speakers, paths.Length);
        float[][] clips = [.. Enumerable.Range(0, speakers)
            .Select(i => i < paths.Length ? VibeVoiceGenerator.ReadVoice(_weights, ReadClip(paths[i])) : builtIn[i] is { } speaker ? VibeVoiceGenerator.ReadVoice(_weights, speaker.Latents) : [])
            .TakeWhile(clip => clip.Length > 0)];
        int[] prompt = VibeVoiceTtsPromptBuilder.BuildPrompt(text => _tokenizer.Encode(text), script, [.. clips.Select(clip => clip.Length / _weights.HiddenSize)]);
        if (prompt.Length > _context / 3) // speech takes up to twice as many steps as its text
            throw new ArgumentException($"The text is too long for VibeVoice: {prompt.Length} tokens leave no room for their speech. Send it in parts.");
        int most = Math.Min(StepsPerPromptToken * prompt.Length, _context - prompt.Length);
        float[] last = [];
        foreach (float[] sound in VibeVoiceGenerator.Speak(_weights, _positive, _negative, prompt, [.. clips.SelectMany(c => c)], request.Steps ?? DefaultSteps, Guidance, most, rng))
        {
            ct.ThrowIfCancellationRequested();
            if (last.Length > 0) yield return last;
            last = sound;
        }
        yield return SpeechLevel.End(last, DefaultSampleRate); // the model often stops on the last sound itself
    }

    private static string[] Clips(string? paths) => string.IsNullOrEmpty(paths) ? [] : File.Exists(paths) ? [paths] : paths.Split(';', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);

    /// <summary>A clip to copy: one channel, 24 kHz, 30 s at most, and as loud as the clips that the model learned from.</summary>
    private static float[] ReadClip(string path)
    {
        var (samples, rate, channels) = WavReader.ReadWav(path);
        float[] mono = AudioResampler.Resample(channels == 1 ? samples : AudioDownmixer.DownmixToMono(samples, channels), rate, VibeVoiceTtsWeights.SampleRate);
        if (mono.Length < VibeVoiceTtsWeights.SamplesPerFrame) throw new ArgumentException($"The reference clip {Path.GetFileName(path)} is too short: VibeVoice needs a few seconds of speech.");
        return VibeVoiceAudioNormalizer.Normalize(mono.Length > LongestClip ? mono[..LongestClip] : mono);
    }

    public void Dispose()
    {
        _positive.Dispose();
        _negative.Dispose();
        _backend.Dispose();
        _weights.Dispose();
        _model.Dispose();
    }
}
