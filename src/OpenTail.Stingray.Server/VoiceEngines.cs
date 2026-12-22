using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.Whisper;
using OpenTail.Stingray.Core.Catalog;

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

/// <summary>The default engines: an installed catalog transcription model (Parakeet v3, else Whisper) and Kokoro for speech.</summary>
internal sealed class CatalogVoiceEngines(IWhisperPipelineProvider whisper) : IVoiceEngines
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

    public VoiceClip Speak(string text, string voice)
    {
        using var tts = KokoroSpeech.Open(voice);
        var result = tts.Generate(new AudioGenerationRequest { Text = text, Voice = voice, Speed = 1f });
        return new VoiceClip(result.ToWavBytes(), result.Duration.TotalSeconds);
    }
}
