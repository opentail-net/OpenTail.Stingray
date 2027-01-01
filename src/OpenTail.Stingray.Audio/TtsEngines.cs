namespace OpenTail.Stingray.Audio;

/// <summary>
/// The TTS engines <c>stingray tts</c> can drive: one list shared by the <c>--engine</c> help text and the
/// unknown-engine error (they had drifted: the help named 5 engines while the code accepted 12), the accepted
/// aliases, and which engines have a sampling step that <c>--seed</c> controls.
/// </summary>
public static class TtsEngines
{
    /// <summary>Canonical engine names in help-text order.</summary>
    public const string Names = "kokoro (default), piper, phonon, f5tts, chatterbox, melo, cosyvoice, parler, qwentts, fishspeech, orpheus, mms, xtts, omnivoice, bark, dia, kyutai, voxcpm2, neutts, moss, higgs, vibevoice, zonos, supertonic, maya1, kitten, neutts-mini, kale";

    private static readonly Dictionary<string, string> Aliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["kokoro"] = "kokoro", ["kokoro-82m"] = "kokoro",
        ["piper"] = "piper", ["piper-lessac"] = "piper",
        ["phonon"] = "phonon", ["phonon-31m-en"] = "phonon",
        ["f5"] = "f5tts", ["f5tts"] = "f5tts", ["f5-tts"] = "f5tts",
        ["chatterbox"] = "chatterbox", ["chatterbox-turbo"] = "chatterbox",
        ["melo"] = "melo", ["melotts"] = "melo",
        ["cosyvoice"] = "cosyvoice", ["cosyvoice3"] = "cosyvoice", ["cosy"] = "cosyvoice",
        ["parler"] = "parler", ["parler-tts"] = "parler", ["parlertts"] = "parler",
        ["qwen"] = "qwentts", ["qwentts"] = "qwentts", ["qwen-tts"] = "qwentts", ["qwen-talker"] = "qwentts",
        ["fish"] = "fishspeech", ["fishspeech"] = "fishspeech", ["fish-speech"] = "fishspeech", ["s2"] = "fishspeech", ["s2-pro"] = "fishspeech",
        ["orpheus"] = "orpheus", ["orpheus-tts"] = "orpheus", ["orpheustts"] = "orpheus",
        ["maya1"] = "maya1", ["maya-1"] = "maya1", ["maya"] = "maya1", ["kitten"] = "kitten", ["kitten-tts"] = "kitten", ["kittentts"] = "kitten", ["neutts-mini"] = "neutts-mini", ["neuttsmini"] = "neutts-mini", ["neutts-mini-1"] = "neutts-mini", ["kale"] = "kale", ["kale-tts"] = "kale",
        ["mms"] = "mms", ["mms-tts"] = "mms", ["mmstts"] = "mms",
        ["xtts"] = "xtts", ["xtts-v2"] = "xtts", ["xttsv2"] = "xtts",
        ["omnivoice"] = "omnivoice", ["omni"] = "omnivoice", ["k2-omnivoice"] = "omnivoice",
        ["bark"] = "bark", ["suno-bark"] = "bark",
        ["dia"] = "dia", ["dia-1.6b"] = "dia",
        ["kyutai"] = "kyutai", ["kyutai-tts"] = "kyutai",
        ["voxcpm2"] = "voxcpm2", ["voxcpm"] = "voxcpm2", ["neutts"] = "neutts", ["neutts-2e"] = "neutts", ["moss"] = "moss", ["moss-tts-nano"] = "moss", ["higgs"] = "higgs", ["higgs-audio"] = "higgs", ["vibevoice"] = "vibevoice", ["zonos"] = "zonos", ["zonos3"] = "zonos", ["zonos3-mini"] = "zonos", ["supertonic"] = "supertonic", ["supertonic3"] = "supertonic", ["supertonic-3"] = "supertonic",
    };

    /// <summary>The canonical engine name for an accepted spelling, or null if unknown.</summary>
    public static string? Canonical(string name) => Aliases.TryGetValue(name.Trim(), out var c) ? c : null;

    /// <summary>Whether <c>--seed</c> changes this engine's output (the engine has a sampling step wired to <c>AudioGenerationRequest.Seed</c>).</summary>
    public static bool HonorsSeed(string canonical) => canonical is "fishspeech" or "parler" or "qwentts" or "xtts" or "mms" or "cosyvoice" or "omnivoice" or "bark" or "dia" or "kyutai" or "voxcpm2" or "neutts" or "moss" or "higgs" or "vibevoice" or "neutts-mini" or "zonos" or "supertonic" or "phonon" or "piper" or "melo" or "chatterbox" or "orpheus" or "f5tts" or "maya1";

    /// <summary>Every canonical name (without the "(default)" annotation), for tests and tooling.</summary>
    public static IReadOnlyList<string> CanonicalNames { get; } = Aliases.Values.Distinct().ToList();
}
