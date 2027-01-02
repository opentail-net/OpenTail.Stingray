using System.Collections.Concurrent;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Bark;
using OpenTail.Stingray.Audio.Chatterbox;
using OpenTail.Stingray.Audio.CosyVoice;
using OpenTail.Stingray.Audio.Dia;
using OpenTail.Stingray.Audio.F5TTS;
using OpenTail.Stingray.Audio.FishSpeech;
using OpenTail.Stingray.Audio.Kokoro;
using OpenTail.Stingray.Audio.Kyutai;
using OpenTail.Stingray.Audio.MeloTTS;
using OpenTail.Stingray.Audio.MmsTts;
using OpenTail.Stingray.Audio.OmniVoice;
using OpenTail.Stingray.Audio.Orpheus;
using OpenTail.Stingray.Audio.Parler;
using OpenTail.Stingray.Audio.Piper;
using OpenTail.Stingray.Audio.QwenTTS;
using OpenTail.Stingray.Audio.VoxCpm2;
using OpenTail.Stingray.Audio.NeuTts;
using OpenTail.Stingray.Audio.NeuTtsMini;
using OpenTail.Stingray.Audio.MossTts;
using OpenTail.Stingray.Audio.HiggsAudio;
using OpenTail.Stingray.Audio.VibeVoice;
using OpenTail.Stingray.Audio.Xtts;
using OpenTail.Stingray.Audio.Phonon;
using OpenTail.Stingray.Audio.Zonos;
using OpenTail.Stingray.Audio.Supertonic;
using OpenTail.Stingray.Core.Catalog;

namespace OpenTail.Stingray.Server.Speech;

/// <summary>
/// What one speech engine can take beyond its text (features plan 8.x). The route refuses a control the engine does not use, rather
/// than ignoring it: an ignored voice or an ignored reference clip is a silent wrong answer.
/// </summary>
public sealed record TtsEngineCapabilities(
    bool NamedVoices,
    bool Speed,
    bool Seed,
    bool ReferenceAudio,
    bool Instructions,
    string Note,
    bool Language = false);

/// <summary>The capability table of every speech engine the server can serve, one row per engine, from what each pipeline reads.</summary>
public static class TtsEngineCatalog
{
    public static TtsEngineCapabilities For(string engine) => engine switch
    {
        "kokoro" => new(true, true, false, false, false,
            "Named voice packs (kokoro-voice-<name>.gguf beside the model); af_heart by default."),
        "phonon" => new(true, true, true, false, false,
            "English, 24 kHz. Its own voice (default) and voices/NAME.safetensors beside the model. Supports speed and Phonon controls. Reference-audio cloning and free-text instructions are unavailable."),
        "piper" => new(false, true, true, false, false,
            "One voice per model file: the model is the voice."),
        "melo" => new(true, true, true, false, false,
            "Speaker names EN-US, EN-BR, ZH (the CLI help lists them)."),
        "chatterbox" => new(true, false, true, true, false,
            "Turbo (one .gguf file) speaks English with its own voice, and makes sounds such as [laugh], [sigh] and [clear throat] in the text. The original (its maker's folder) speaks 23 languages ('language' names one, such as de or pt; English by default) and copies a voice from a reference clip " +
            "of about ten seconds. Preset voice resemble_default. Speed is not wired.", Language: true),
        "f5tts" => new(false, true, true, true, false,
            "Voice cloning from a reference clip: send the clip and its exact transcript (reference_text). No named voices."),
        "orpheus" => new(true, false, true, false, false,
            "Named voices (tara is the default). Emotion tags such as <laugh> in the text are passed through to the model."),
        "kitten" => new(true, true, false, false, false,
            "English, 24 kHz. Voices: Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki and Leo (default)."),
        "kale" => new(true, true, false, false, false,
            "English, 24 kHz. Voices: kenzie (default), simone, amy, frankie, darlene, owen, toby, jack, earl and magnus, or those in the voices folder beside the model."),
        "neutts-mini" => new(true, false, true, true, false,
            "24 kHz. Voices: amelia (default) and oscar speak English; jonas, lena, felix (German), camille, chloe, louis (French), lucia, carmen, diego (Spanish), giulia, marco (Italian), rafael, beatriz (Portuguese). " +
            "Copies a voice from a recording of up to 20 seconds and its exact text (reference_text).", Language: true),
        "maya1" => new(false, false, true, false, true,
            "English. The voice is made from a description of it (instructions): age, accent, pitch, timbre and pace. Sounds such as <laugh>, <sigh> and <whisper> may stand in the text."),
        "parler" => new(false, false, true, false, true,
            "Voice is a free-text caption (instructions): speaker, pitch, pace and recording. Named speakers are written into the caption."),
        "fishspeech" => new(false, false, true, false, false,
            "Seed only. Reference-clip cloning is in the model, not wired here."),
        "cosyvoice" => new(false, false, true, true, false,
            "Reference-clip cloning with the clip and its transcript. Named voices are not wired for CosyVoice 3."),
        "mms" => new(false, true, true, false, false,
            "One language voice per checkpoint; seed and speaking rate."),
        "xtts" => new(false, false, true, true, false,
            "Voice cloning only: a reference clip is required (3 to 10 seconds)."),
        "omnivoice" => new(false, true, true, false, true,
            "Zero-shot text to speech. 'instructions' sets the instruction field (a style caption). The length is estimated from the text, " +
            "so speed scales it. Voice cloning from a reference clip is not wired yet."),
        "bark" => new(true, false, true, false, false,
            "'voice' names one of suno's speakers (for example en_speaker_0), kept in the checkpoint's speaker_embeddings folder or in STINGRAY_TTS_BARK_VOICES; a name that is not installed is refused, " +
            "and 'random' lets the model make one up. Seed. More than about 15 s of speech is said in pieces by the same speaker. " +
            "With vocos-encodec-24khz/pytorch_model.bin (huggingface.co/charactr/vocos-encodec-24khz) in the checkpoint folder the voice loses its metallic buzz."),
        "dia" => new(false, false, true, false, false,
            "English. Two speakers, [S1] and [S2] in the text; text without tags is said by the first. Seed only: no named voices, no speed control, no voice cloning. " +
            "The DAC codec file is the companion (STINGRAY_TTS_DIA_AUX)."),
        "kyutai" => new(true, false, true, false, false,
            "English and French. 'voice' names a voice file of kyutai/tts-voices kept under voices/ in the checkpoint folder (for example " +
            "alba-mackenna/casual); the first installed one by default, and a name that is not installed is refused. Seed; no speed control and no " +
            "cloning from a clip. <break time=\"1s\"/> in the text makes a pause."),
        "voxcpm2" => new(false, false, true, true, true,
            "30 languages, 48 kHz. 'instructions' describes the voice (\"a young woman, gentle and sweet voice\"); without it the model picks one. Copies the voice of a reference clip, more " +
            "closely with its transcript (reference_text)."),
        "neutts" => new(true, false, true, false, true,
            "English, 24 kHz. 'voice' names a speaker (emily, paul, sophie or steven; also dave, greta, jo, juliette and mateo). 'instructions' names a mood: neutral, angry, disgusted, fearful, " +
            "happy, sad or surprised."),
        "moss" => new(false, false, true, true, false,
            "48 kHz, from a 193 MB file. The seed picks the voice, or it copies the voice of a reference clip; the transcript is not needed."),
        "higgs" => new(false, false, true, true, true,
            "The seed picks the voice, or it copies the voice of a reference clip (its transcript is optional). 'instructions' names a manner of speaking, such as whispering, " +
            "elation or speed_slow. The text may hold the makers' tags, such as <|prosody:pause|> or <|sfx:laughter|>Haha."),
        "vibevoice" => new(true, false, true, true, false,
            "English and Chinese. Says a conversation of up to four speakers in one go: 'Speaker 1: Hello.' on a line, 'Speaker 2: Hi!' on the next. 'voice' names the built-in voice of the " +
            "first speaker, or is 'random' for voices that the model makes up; or the first speaker copies the voice of a reference clip; the transcript is not needed."),
        "zonos" => new(true, false, true, true, false,
            "English and 42 more languages, 44.1 kHz. 'voice' names a ready voice kept under voices/ beside the model (savannah by default; also cillian, imogen, jett, morgana, rupert, sakura, " +
            "thaddeus, willow and wyatt), or is 'random' for one that the model makes up; or it copies the voice of a reference clip; the transcript is not needed."),
        "supertonic" => new(true, true, true, false, false,
            "31 languages ('language' names one, such as de or pt; English by default), 44.1 kHz. 'voice' is F1 to F5 or M1 to M5 (F1 by default). It does not copy voices.", Language: true),
        "qwentts" => new(true, false, true, false, true,
            "Speaker presets are read from CustomVoice checkpoints; VoiceDesign checkpoints accept free-text instructions. Base checkpoints accept neither option."),
        _ => throw new ArgumentOutOfRangeException(nameof(engine), engine, "Not a speech engine."),
    };
}

/// <summary>Loads one speech engine from its configured checkpoint. The only place the server names a pipeline class.</summary>
public interface ITtsEngineFactory
{
    ITextToSpeechPipeline Create(string engine, string modelPath, string? auxiliaryPath);
}

internal sealed class DefaultTtsEngineFactory : ITtsEngineFactory
{
    public ITextToSpeechPipeline Create(string engine, string modelPath, string? auxiliaryPath) => engine switch
    {
        "piper" => PiperPipeline.FromConfigFile(modelPath.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) && File.Exists(modelPath + ".json")
            ? modelPath + ".json" : modelPath),
        "phonon" => PhononPipeline.Load(modelPath, "default"),
        "melo" => MeloPipeline.Load(modelPath),
        "chatterbox" => ChatterboxMultilingualPipeline.LoadEither(modelPath),
        "f5tts" => F5TtsPipeline.Load(modelPath, auxiliaryPath),
        "orpheus" => OrpheusPipeline.Load(modelPath),
        "kitten" => KittenPipeline.Load(modelPath),
        "kale" => KokoroPipeline.LoadPyTorch(modelPath),
        "neutts-mini" => NeuTtsMiniPipeline.Load(modelPath),
        "maya1" => Maya1Pipeline.Load(modelPath),
        "parler" => ParlerFullPipeline.Load(modelPath, auxiliaryPath),
        "fishspeech" => FishSpeechFullPipeline.Load(modelPath, auxiliaryPath),
        "cosyvoice" => modelPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            ? CosyVoice3Pipeline.Load(modelPath)
            : CosyVoicePipeline.Load(modelPath),
        "mms" => MmsTtsPipeline.Load(modelPath),
        "xtts" => XttsPipeline.Load(modelPath),
        "qwentts" => QwenTtsPipeline.Load(modelPath),
        "omnivoice" => OmniVoicePipeline.Load(modelPath),
        "bark" => BarkPipeline.Load(modelPath),
        "dia" => DiaPipeline.Load(modelPath, auxiliaryPath ?? throw new InvalidOperationException(
            "Dia needs its DAC codec file: set STINGRAY_TTS_DIA_AUX to parler-tts-mini-v1.safetensors.")),
        "kyutai" => KyutaiTtsPipeline.Load(modelPath),
        "voxcpm2" => VoxCpm2Pipeline.Load(modelPath),
        "neutts" => NeuTtsPipeline.Load(modelPath),
        "moss" => MossTtsPipeline.Load(modelPath),
        "higgs" => HiggsPipeline.Load(modelPath),
        "vibevoice" => VibeVoicePipeline.Load(modelPath),
        "zonos" => ZonosPipeline.Load(modelPath),
        "supertonic" => SupertonicPipeline.Load(modelPath),
        _ => throw new ArgumentOutOfRangeException(nameof(engine), engine, "Not a speech engine the server loads from a path."),
    };
}

/// <summary>
/// The speech engines loaded from their configured paths (its checkpoint variable and an optional companion variable, see <c>ServerEnvironmentOverrides.TtsVariables</c>). An engine loads
/// on first use and stays resident; a generation holds the engine's lock, so one engine never runs two requests at once.
/// </summary>
public sealed class TtsEngineRegistry(ITtsEngineFactory factory, IOptions<OpenTailStingrayServerOptions> options) : IDisposable
{
    private sealed class Slot
    {
        public readonly object Gate = new();
        public ITextToSpeechPipeline? Pipeline;
    }

    private readonly ConcurrentDictionary<string, Slot> _slots = new(StringComparer.Ordinal);

    /// <summary>The configured checkpoint path of an engine, or null when none is set.</summary>
    public string? ConfiguredModel(string engine) =>
        options.Value.TtsModelPaths.TryGetValue(engine, out string? path) && !string.IsNullOrWhiteSpace(path)
            ? path
            : engine == "phonon" && ModelHome.TryResolveModelPath("phonon-31m-en", out string? installed) ? installed : null;

    /// <summary>The configured companion path (tokenizer or vocabulary) of an engine, or null.</summary>
    public string? ConfiguredAuxiliary(string engine) =>
        options.Value.TtsAuxiliaryPaths.TryGetValue(engine, out string? path) && !string.IsNullOrWhiteSpace(path) ? path : null;

    /// <summary>
    /// Locks the engine and returns it for one generation. Throws <see cref="SpeechModelUnavailableException"/> when no checkpoint is
    /// configured, the path does not exist, or the engine fails to load. The caller disposes the lease, which releases the lock.
    /// </summary>
    public TtsEngineLease Acquire(string engine)
    {
        string? model = ConfiguredModel(engine);
        if (model is null)
            throw new SpeechModelUnavailableException(engine,
                $"The speech engine '{engine}' has no checkpoint configured. Set {(ServerEnvironmentOverrides.TtsVariables.TryGetValue(engine, out var variables) ? variables.Model : "its checkpoint variable")} to its checkpoint path.");
        if (!File.Exists(model) && !Directory.Exists(model))
            throw new SpeechModelUnavailableException(engine, $"The checkpoint for speech engine '{engine}' does not exist: {model}");

        Slot slot = _slots.GetOrAdd(engine, _ => new Slot());
        Monitor.Enter(slot.Gate);
        try
        {
            if (slot.Pipeline is null)
            {
                try
                {
                    slot.Pipeline = factory.Create(engine, model, ConfiguredAuxiliary(engine));
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    throw new SpeechModelUnavailableException(engine, $"Speech engine '{engine}' could not be loaded from {model}: {ex.Message}");
                }
            }
            return new TtsEngineLease(slot.Pipeline, slot.Gate);
        }
        catch
        {
            Monitor.Exit(slot.Gate);
            throw;
        }
    }

    public void Dispose()
    {
        foreach (Slot slot in _slots.Values)
        {
            lock (slot.Gate)
            {
                (slot.Pipeline as IDisposable)?.Dispose();
                slot.Pipeline = null;
            }
        }
    }
}

/// <summary>One engine held for one generation. Disposing it releases the engine's lock.</summary>
public readonly struct TtsEngineLease(ITextToSpeechPipeline pipeline, object gate) : IDisposable
{
    public ITextToSpeechPipeline Pipeline { get; } = pipeline;

    public void Dispose() => Monitor.Exit(gate);
}
