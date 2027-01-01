using System.Text.Json;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Speech;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>Helpers of <c>/v1/audio/speech</c> and <c>/v1/audio/engines</c> (features plan 8.x).</summary>
internal static class SpeechRoute
{
    /// <summary>The model names OpenAI clients send for speech. They mean Kokoro, which is the server's default voice.</summary>
    internal static bool IsOpenAiDefaultSpeechModel(string? model) => model is "tts-1" or "tts-1-hd" or "gpt-4o-mini-tts";

    /// <summary>The voice an engine uses when the request names none, or null for an engine with no named voices.</summary>
    internal static string? DefaultVoice(string engine) => engine switch
    {
        "kokoro" => "af_heart",
        "melo" => "EN-US",
        "chatterbox" => "resemble_default",
        "orpheus" => "tara",
        _ => null,
    };

    /// <summary>
    /// A control the engine cannot use, as a refusal message; null when every control in the request is one the engine reads. An ignored
    /// voice or reference clip would give a silently different answer, so the route refuses it instead.
    /// </summary>
    internal static string? SpeechRefusal(string engine, TtsEngineCapabilities caps, SpeechRequest req)
    {
        if (req.Phonon is { } phonon)
        {
            if (engine != "phonon") return "'phonon' controls require the Phonon engine.";
            try { phonon.Validate(); }
            catch (ArgumentException ex) { return ex.Message; }
            if (req.Speed != 1 && phonon.DurationDelta is not null) return "Choose speed or duration_delta, one at a time.";
        }
        if (!string.IsNullOrWhiteSpace(req.Instructions) && !caps.Instructions)
            return $"'instructions' is not supported by '{engine}'. {caps.Note}";
        if (req.ReferenceAudio is not null && !caps.ReferenceAudio)
            return $"'reference_audio' (voice cloning) is not supported by '{engine}'. {caps.Note}";
        if (req.ReferenceAudio is null && engine == "xtts")
            return "XTTS-v2 needs 'reference_audio': it clones a voice and has no built-in speakers.";
        if (req.ReferenceAudio is not null && engine == "f5tts" && string.IsNullOrWhiteSpace(req.ReferenceText))
            return "'reference_text' (the exact transcript of the reference clip) is required for F5-TTS.";
        if (req.Seed is not null && !caps.Seed)
            return $"'seed' is not supported by '{engine}'.";
        if (!string.IsNullOrWhiteSpace(req.Voice) && !caps.NamedVoices && engine != "parler")
            return $"'voice' is not supported by '{engine}'. {caps.Note}";
        if (req.Speed != 1.0f && !caps.Speed)
            return $"'speed' is not supported by '{engine}'.";
        if (!string.IsNullOrWhiteSpace(req.Language) && !caps.Language)
            return $"'language' is not supported by '{engine}'. {caps.Note}";
        return null;
    }

    /// <summary>Generates one request and returns its WAV, and records the output's length for the audio metrics.</summary>
    internal static byte[] GenerateWav(ITextToSpeechPipeline pipeline, AudioGenerationRequest request, HttpContext ctx)
    {
        var result = pipeline.Generate(request);
        ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = result.Duration.TotalSeconds; // output audio, for opentail.audio.* metrics
        return result.ToWavBytes();
    }

    internal static async Task WriteSpeechErrorAsync(HttpContext ctx, int status, string type, string message)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse(type, message), OpenTailStingrayJsonContext.Default.ErrorResponse),
            ctx.RequestAborted);
    }

    /// <summary>Every speech engine the server knows, with what it takes and whether its checkpoint is configured and present.</summary>
    internal static SpeechEngineInfo[] DescribeEngines(TtsEngineRegistry registry) =>
        TtsEngines.CanonicalNames
            .OrderBy(name => name, StringComparer.Ordinal)
            .Select(name =>
            {
                TtsEngineCapabilities caps = TtsEngineCatalog.For(name);
                string? path = name == "kokoro" ? null : registry.ConfiguredModel(name);
                return new SpeechEngineInfo(
                    name,
                    Configured: name == "kokoro" || path is not null,
                    CheckpointPresent: name == "kokoro" ? true : path is not null && (File.Exists(path) || Directory.Exists(path)),
                    NamedVoices: caps.NamedVoices,
                    Speed: caps.Speed,
                    Seed: caps.Seed,
                    ReferenceAudio: caps.ReferenceAudio,
                    Instructions: caps.Instructions,
                    Language: caps.Language,
                    DefaultVoice: DefaultVoice(name),
                    Note: caps.Note);
            })
            .ToArray();
}

/// <summary>The answer of <c>GET /v1/audio/voices</c>: the installed voices of a spoken conversation, the default first.</summary>
public sealed record VoiceList(string[] Voices);

/// <summary>One speech engine as <c>GET /v1/audio/engines</c> reports it.</summary>
public sealed record SpeechEngineInfo(
    string Name,
    bool Configured,
    bool CheckpointPresent,
    bool NamedVoices,
    bool Speed,
    bool Seed,
    bool ReferenceAudio,
    bool Instructions,
    bool Language,
    string? DefaultVoice,
    string Note);
