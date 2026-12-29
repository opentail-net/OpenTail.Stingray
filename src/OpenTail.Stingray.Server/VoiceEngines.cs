using System.Text.RegularExpressions;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.NeuTts;
using OpenTail.Stingray.Audio.Phonon;
using OpenTail.Stingray.Audio.Piper;
using OpenTail.Stingray.Audio.Whisper;
using OpenTail.Stingray.Core.Catalog;
using OpenTail.Stingray.Server.Speech;
using OpenTail.Stingray.Server.Voice;

namespace OpenTail.Stingray.Server;

/// <summary>
/// The speech engines of the voice route (plan 3.2): transcription and speech. An interface, so the route can be tested with fakes
/// (plan 3.4) and so the default engines can be replaced without touching the route.
/// </summary>
public interface IVoiceEngines
{
    /// <summary>Transcribes mono samples. Throws <c>TranscriptionModelUnavailableException</c> when the transcription model is not installed.</summary>
    string Transcribe(float[] samples, int sampleRate);

    /// <summary>Speaks the text with the named voice; the WAV and the length of its audio.</summary>
    VoiceClip Speak(string text, string voice);

    /// <summary>Whether this voice can deliver audio before the sentence is complete.</summary>
    bool Streams(string voice) => false;

    /// <summary>Speak on this thread, stopping when the callback returns false.</summary>
    void Speak(string text, string voice, Func<float[], bool> piece)
    {
        var clip = Speak(text, voice);
        using var stream = new MemoryStream(clip.Wav);
        var (samples, rate, _) = WavReader.ReadWav(stream);
        if (rate != SpeechTurnDetector.Rate) samples = AudioResampler.Resample(samples, rate, SpeechTurnDetector.Rate);
        piece(samples);
    }

    /// <summary>
    /// The voices <see cref="Speak"/> can use now, the default first; empty when no speech model is installed. Only voices whose speaker stays
    /// the same from one call to the next belong here: an answer is spoken one sentence at a time.
    /// </summary>
    IReadOnlyList<string> InstalledVoices { get; }
}

/// <summary>Which voices are installed, which one is the default, and what a request for any other is told.</summary>
internal static partial class VoiceChoice
{
    /// <summary>The installed Piper voice, by its catalog id. It is one speaker, so it is one voice.</summary>
    internal const string Piper = "piper-lessac";

    /// <summary>What a NeuTTS speaker is called here ("neutts-emily"), so that no two engines share a name.</summary>
    internal const string NeuTtsPrefix = "neutts-";

    /// <summary>Kokoro's default voice; its file is part of the catalog bundle.</summary>
    internal const string DefaultKokoro = "af_heart";
    /// <summary>What a Phonon voice is called here ("phonon-Zoey"); "phonon-default" is the checkpoint's own.</summary>
    internal const string PhononPrefix = "phonon-";
    internal const string PhononDefault = PhononPrefix + PhononPipeline.DefaultVoice;

    /// <summary>A Kokoro voice name is part of a file name, so it holds nothing that could name another folder.</summary>
    [GeneratedRegex(@"^[a-z0-9_]{1,40}\z")]
    internal static partial Regex KokoroName();

    /// <summary>
    /// The voices of the installed models, given their main files (null: not installed): af_heart, the other Kokoro voices whose file is beside
    /// the model, then Piper, then the speakers of NeuTTS.
    /// </summary>
    internal static IReadOnlyList<string> Installed(string? kokoroModel, string? piperModel, bool neuTts = false)
    {
        const string prefix = "kokoro-voice-", suffix = ".gguf";
        var voices = new List<string>();
        if (kokoroModel is not null)
        {
            voices.AddRange(Directory.EnumerateFiles(Path.GetDirectoryName(Path.GetFullPath(kokoroModel))!, prefix + "*" + suffix)
                .Select(path => Path.GetFileName(path))
                .Where(name => name.StartsWith(prefix, StringComparison.Ordinal) && name.EndsWith(suffix, StringComparison.Ordinal))
                .Select(name => name[prefix.Length..^suffix.Length])
                .Where(name => KokoroName().IsMatch(name))
                .OrderBy(name => name != DefaultKokoro)
                .ThenBy(name => name, StringComparer.Ordinal));
        }
        if (piperModel is not null) voices.Add(Piper);
        if (neuTts) voices.AddRange(NeuTtsPipeline.Speakers.Select(speaker => NeuTtsPrefix + speaker));
        return voices;
    }

    /// <summary>The voice of a request that names none. With nothing installed it is af_heart, whose refusal says what to install.</summary>
    internal static string Default(IReadOnlyList<string> installed) => installed.Count > 0 ? installed[0] : DefaultKokoro;

    /// <summary>What a request for a voice that is not installed is told.</summary>
    internal static string Refusal(string voice, IReadOnlyList<string> installed)
    {
        if (voice.Length > 40) voice = voice[..40] + "...";
        return installed.Count > 0
            ? $"The voice '{voice}' is not installed. Installed voices: {string.Join(", ", installed)}."
            : $"The voice '{voice}' is not installed, and no other voice is either. Run `stingray setup -t speak -y`.";
    }
}

/// <summary>A spoken clip: the WAV bytes and the length of the audio in seconds.</summary>
public readonly record struct VoiceClip(byte[] Wav, double Seconds);

/// <summary>The installed speech model (or its voice file) is missing: the catalog entry is not installed, or the voice is not in it.</summary>
internal sealed class SpeechModelUnavailableException(string modelId, string message) : Exception(message)
{
    public string ModelId { get; } = modelId;
}

/// <summary>
/// Opens Kokoro the way <c>stingray speak</c> does: the installed catalog model with its voice file beside it. A bare
/// <c>new KokoroPipeline()</c> has no weights loaded and speaks garbled audio, so the server never uses it.
/// </summary>
internal static class KokoroSpeech
{
    /// <summary>The catalog id of the default speech model (what <c>stingray speak</c> uses without a model).</summary>
    internal const string ModelId = "kokoro-82m";

    /// <summary>A pipeline that owns the loaded model; dispose it when done.</summary>
    /// <exception cref="SpeechModelUnavailableException">The model or the voice is not installed.</exception>
    internal static KokoroPipeline Open(string voice)
    {
        // The name becomes part of a file name, and /v1/audio/speech passes the client's own.
        if (!VoiceChoice.KokoroName().IsMatch(voice))
            throw new SpeechModelUnavailableException(ModelId, $"'{voice}' is not a voice name.");
        if (!ModelHome.TryResolveModelPath(ModelId, out string? modelPath) || modelPath is null)
            throw new SpeechModelUnavailableException(ModelId,
                $"The speech model '{ModelId}' is not installed. Run `stingray setup -t speak -y`.");
        string voicePath = Path.Combine(Path.GetDirectoryName(modelPath)!, "kokoro-voice-" + voice + ".gguf");
        if (!File.Exists(voicePath))
            throw new SpeechModelUnavailableException(ModelId,
                $"The voice '{voice}' is not installed beside the speech model (expected {Path.GetFileName(voicePath)}).");
        return new KokoroPipeline(KokoroModel.Load(modelPath, voicePath));
    }
}

/// <summary>
/// The default engines: an installed catalog transcription model (Parakeet v3, else Whisper), and Kokoro, Piper or NeuTTS for speech. NeuTTS is the one that <paramref name="speech"/>
/// keeps loaded for <c>/v1/audio/speech</c>: loading it for every sentence would take longer than saying it.
/// </summary>
internal sealed class CatalogVoiceEngines(IWhisperPipelineProvider whisper, TtsEngineRegistry? speech = null) : IVoiceEngines
{
    public string Transcribe(float[] samples, int sampleRate)
    {
        using var asr = whisper.Create(whisper.VoiceModel);
        return asr.Transcribe(new SpeechToTextRequest
        {
            AudioSamples = samples,
            SampleRate = sampleRate,
            Task = SpeechTask.Transcribe,
            Temperature = 0f,
            EnableTimestamps = false,
        }).Text.Trim();
    }

    public IReadOnlyList<string> InstalledVoices
    {
        get
        {
            var voices = VoiceChoice.Installed(PathOf(KokoroSpeech.ModelId), PathOf(VoiceChoice.Piper), File.Exists(speech?.ConfiguredModel("neutts"))).ToList();
            string? phonon = speech?.ConfiguredModel("phonon");
            if (phonon is not null && (File.Exists(phonon) || Directory.Exists(phonon)))
                voices.AddRange(PhononPipeline.VoicesBeside(phonon).Select(name => VoiceChoice.PhononPrefix + name));
            return voices;
        }
    }

    private static string? PathOf(string modelId) => ModelHome.TryResolveModelPath(modelId, out string? path) ? path : null;

    private static ITextToSpeechPipeline Open(string voice)
    {
        if (voice != VoiceChoice.Piper) return KokoroSpeech.Open(voice);
        string model = PathOf(VoiceChoice.Piper) ?? throw new SpeechModelUnavailableException(VoiceChoice.Piper,
            $"The voice '{VoiceChoice.Piper}' is not installed. Run `stingray setup {VoiceChoice.Piper}`.");
        return PiperPipeline.FromConfigFile(model + ".json");
    }

    public bool Streams(string voice) => speech is not null &&
        (voice == PhononPipeline.DefaultVoice || voice.StartsWith(VoiceChoice.PhononPrefix, StringComparison.Ordinal));

    public void Speak(string text, string voice, Func<float[], bool> piece)
    {
        if (Streams(voice))
        {
            using var lease = speech!.Acquire("phonon");
            var pipeline = (PhononPipeline)lease.Pipeline;
            pipeline.Speak(new AudioGenerationRequest { Text = text,
                Voice = voice == PhononPipeline.DefaultVoice ? voice : voice[VoiceChoice.PhononPrefix.Length..] }, piece);
            return;
        }
        var clip = Speak(text, voice);
        using var stream = new MemoryStream(clip.Wav);
        var (samples, rate, _) = WavReader.ReadWav(stream);
        if (rate != SpeechTurnDetector.Rate) samples = AudioResampler.Resample(samples, rate, SpeechTurnDetector.Rate);
        piece(samples);
    }

    public VoiceClip Speak(string text, string voice)
    {
        if (speech is not null && voice.StartsWith(VoiceChoice.NeuTtsPrefix, StringComparison.Ordinal))
        {
            using var lease = speech.Acquire("neutts");
            var said = lease.Pipeline.Generate(new AudioGenerationRequest { Text = text, Voice = voice[VoiceChoice.NeuTtsPrefix.Length..], Speed = 1f });
            return new VoiceClip(said.ToWavBytes(), said.Duration.TotalSeconds);
        }
        if (speech is not null && (voice == PhononPipeline.DefaultVoice || voice.StartsWith(VoiceChoice.PhononPrefix, StringComparison.Ordinal)))
        {
            using var lease = speech.Acquire("phonon");
            var said = lease.Pipeline.Generate(new AudioGenerationRequest { Text = text, Voice = voice == PhononPipeline.DefaultVoice ? voice : voice[VoiceChoice.PhononPrefix.Length..], Speed = 1f });
            return new VoiceClip(said.ToWavBytes(), said.Duration.TotalSeconds);
        }
        using var tts = Open(voice);
        var result = tts.Generate(new AudioGenerationRequest { Text = text, Voice = voice, Speed = 1f });
        return new VoiceClip(result.ToWavBytes(), result.Duration.TotalSeconds);
    }
}
