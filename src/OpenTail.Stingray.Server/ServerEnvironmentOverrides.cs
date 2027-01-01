using System.Globalization;

namespace OpenTail.Stingray.Server;

/// <summary>
/// Applies the server host's legacy <c>STINGRAY_*</c> overrides after configuration binding.
/// Keeping this in one tested resolver makes the effective precedence explicit:
/// environment values that parse successfully win over the already-bound options.
/// </summary>
public static class ServerEnvironmentOverrides
{
    /// <summary>
    /// The checkpoint and companion variable of each speech engine the server loads from a path. Written out in full so the
    /// environment-variable inventory can see every name. Kokoro is not listed: it loads from the model home. The keys must match
    /// <c>TtsEngines.CanonicalNames</c> minus kokoro; <c>ServerEnvironmentOverridesTests</c> checks that.
    /// </summary>
    public static IReadOnlyDictionary<string, (string Model, string Auxiliary)> TtsVariables { get; } =
        new Dictionary<string, (string Model, string Auxiliary)>(StringComparer.Ordinal)
        {
            ["piper"] = ("STINGRAY_TTS_PIPER", "STINGRAY_TTS_PIPER_AUX"),
            ["phonon"] = ("STINGRAY_TTS_PHONON", "STINGRAY_TTS_PHONON_AUX"),
            ["melo"] = ("STINGRAY_TTS_MELO", "STINGRAY_TTS_MELO_AUX"),
            ["chatterbox"] = ("STINGRAY_TTS_CHATTERBOX", "STINGRAY_TTS_CHATTERBOX_AUX"),
            ["f5tts"] = ("STINGRAY_TTS_F5TTS", "STINGRAY_TTS_F5TTS_AUX"),
            ["kitten"] = ("STINGRAY_TTS_KITTEN", "STINGRAY_TTS_KITTEN_AUX"),
            ["kale"] = ("STINGRAY_TTS_KALE", "STINGRAY_TTS_KALE_AUX"),
            ["neutts-mini"] = ("STINGRAY_TTS_NEUTTS_MINI", "STINGRAY_TTS_NEUTTS_MINI_AUX"),
            ["maya1"] = ("STINGRAY_TTS_MAYA1", "STINGRAY_TTS_MAYA1_AUX"),
            ["orpheus"] = ("STINGRAY_TTS_ORPHEUS", "STINGRAY_TTS_ORPHEUS_AUX"),
            ["parler"] = ("STINGRAY_TTS_PARLER", "STINGRAY_TTS_PARLER_AUX"),
            ["fishspeech"] = ("STINGRAY_TTS_FISHSPEECH", "STINGRAY_TTS_FISHSPEECH_AUX"),
            ["cosyvoice"] = ("STINGRAY_TTS_COSYVOICE", "STINGRAY_TTS_COSYVOICE_AUX"),
            ["mms"] = ("STINGRAY_TTS_MMS", "STINGRAY_TTS_MMS_AUX"),
            ["xtts"] = ("STINGRAY_TTS_XTTS", "STINGRAY_TTS_XTTS_AUX"),
            ["omnivoice"] = ("STINGRAY_TTS_OMNIVOICE", "STINGRAY_TTS_OMNIVOICE_AUX"),
            ["bark"] = ("STINGRAY_TTS_BARK", "STINGRAY_TTS_BARK_AUX"),
            ["dia"] = ("STINGRAY_TTS_DIA", "STINGRAY_TTS_DIA_AUX"),
            ["kyutai"] = ("STINGRAY_TTS_KYUTAI", "STINGRAY_TTS_KYUTAI_AUX"),
            ["voxcpm2"] = ("STINGRAY_TTS_VOXCPM2", "STINGRAY_TTS_VOXCPM2_AUX"),
            ["neutts"] = ("STINGRAY_TTS_NEUTTS", "STINGRAY_TTS_NEUTTS_AUX"),
            ["moss"] = ("STINGRAY_TTS_MOSS", "STINGRAY_TTS_MOSS_AUX"),
            ["higgs"] = ("STINGRAY_TTS_HIGGS", "STINGRAY_TTS_HIGGS_AUX"),
            ["vibevoice"] = ("STINGRAY_TTS_VIBEVOICE", "STINGRAY_TTS_VIBEVOICE_AUX"),
            ["supertonic"] = ("STINGRAY_TTS_SUPERTONIC", "STINGRAY_TTS_SUPERTONIC_AUX"),
            ["zonos"] = ("STINGRAY_TTS_ZONOS", "STINGRAY_TTS_ZONOS_AUX"),
            ["qwentts"] = ("STINGRAY_TTS_QWENTTS", "STINGRAY_TTS_QWENTTS_AUX"),
        };

    public static IReadOnlyList<string> Apply(OpenTailStingrayServerOptions options,
        Func<string, string?> environment)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(environment);
        var applied = new List<string>();

        ApplyString("STINGRAY_MODEL", value => options.ModelPath = value);
        ApplyString("STINGRAY_MMPROJ", value => options.MmprojPath = value);
        ApplyString("STINGRAY_IMAGE_MODEL", value => options.ImageModelPath = value);
        ApplyString("STINGRAY_MUSICGEN_DIR", value => options.MusicGenDirectory = value);
        ApplyString("STINGRAY_AUDIOGEN_DIR", value => options.AudioGenDirectory = value);
        ApplyString("STINGRAY_STT_SPEAKERS", value => options.SpeakerModelPath = value);
        ApplyString("STINGRAY_VIDEO_MODEL", value => options.VideoModelPath = value);
        ApplyString("STINGRAY_VIDEO_TEXT_ENCODER_DIR", value => options.VideoTextEncoderDirectory = value);
        ApplyString("STINGRAY_VIDEO_TOKENIZER", value => options.VideoTokenizerPath = value);
        ApplyString("STINGRAY_VIDEO_VAE", value => options.VideoVaePath = value);
        // Speech engines the server loads from a checkpoint path (features plan 8.x). Kokoro loads from the model home instead.
        foreach (KeyValuePair<string, (string Model, string Auxiliary)> speech in TtsVariables)
        {
            string engine = speech.Key;
            ApplyString(speech.Value.Model, value => options.TtsModelPaths[engine] = value);
            ApplyString(speech.Value.Auxiliary, value => options.TtsAuxiliaryPaths[engine] = value);
        }
        ApplyInt("STINGRAY_MAX_BATCH", value => value > 0, value => options.MaxBatchSize = value);
        ApplyInt("STINGRAY_MAX_QUEUE", value => value >= 0, value => options.MaxQueuedRequests = value);
        ApplyInt("STINGRAY_MAX_CONCURRENT", value => value > 0, value => options.MaxConcurrentRequests = value);
        // -1 selects the automatic chunk size (PrefillChunkTokens contract).
        ApplyInt("STINGRAY_PREFILL_CHUNK", value => value >= -1, value => options.PrefillChunkTokens = value);
        // 0 = automatic budget, negative = unlimited, positive = explicit MiB (KvBudgetMb contract).
        ApplyLong("STINGRAY_KV_BUDGET_MB", _ => true, value => options.KvBudgetMb = value);
        ApplyLong("STINGRAY_PREFIX_CACHE_MB", _ => true, value => options.PrefixCacheMb = value);
        ApplyLong("STINGRAY_PREFILL_DEQUANT_MB", _ => true, value => options.PrefillDequantCacheMb = value);

        ApplyBackend("STINGRAY_BACKEND", value => options.Backend = value);
        ApplyBackend("STINGRAY_IMAGE_BACKEND", value => options.ImageBackend = value);

        // -1 = TierPlanner sizes the GPU/CPU split, 0 = CPU only, positive = pin that many layers.
        ApplyInt("STINGRAY_N_GPU_LAYERS", value => value >= -1, value => options.NGpuLayers = value);
        ApplyString("STINGRAY_KV_DTYPE", value => options.KvType = value);
        ApplyEnabled("STINGRAY_TQ", () => options.TurboQuant = true);
        ApplyString("STINGRAY_TQ_MODE", value => options.TqMode = value);
        ApplyEnabled("STINGRAY_NO_THINKING", () => options.DisableThinking = true);
        // The default reasoning cap for a request that does not send max_thinking_tokens. 0 (the default) is unlimited, as before (plan 7.2).
        ApplyInt("STINGRAY_MAX_THINKING_TOKENS", value => value >= 0, value => options.Sampling.MaxThinkingTokens = value);
        ApplyEnabled("STINGRAY_PRESERVE_THINKING", () => options.PreserveThinking = true);
        ApplyEnabled("STINGRAY_TOOL_GRAMMAR", () => options.ToolGrammar = true);
        ApplyEnabled("STINGRAY_STREAM_TOOL_ARGUMENTS", () => options.StreamToolArguments = true);
        ApplyString("STINGRAY_CACHE_DIR", value => options.CacheDirectory = value);
        // The folder the cold session lane evicts sessions to (features plan 7.5, 2026-12-18): without it, a session stays hot in memory only.
        ApplyString("STINGRAY_SESSION_DIR", value => options.SessionStorageDirectory = value);
        ApplyString("STINGRAY_COLLECTIONS_DIR", value => options.CollectionsDirectory = value);
        ApplyDouble("STINGRAY_CACHE_MAX_GB", value => double.IsFinite(value) && value > 0, value => options.CacheMaxGb = value);
        ApplyFlag("STINGRAY_CACHE_AUTOLOAD", value => options.CacheAutoLoad = value);
        ApplyString("STINGRAY_MCP_CONFIG", value => options.McpConfigPath = value);
        ApplyString("STINGRAY_SERVER_TOOLS", value => options.ServerToolsDefault = value);
        ApplyInt("STINGRAY_TOOL_MAX_STEPS", value => value > 0, value => options.ToolMaxSteps = value);
        ApplyInt("STINGRAY_TOOL_TIMEOUT_SECONDS", value => value > 0, value => options.ToolTimeoutSeconds = value);
        ApplyInt("STINGRAY_TOOL_RESULT_MAX_CHARS", value => value > 0, value => options.ToolResultMaxChars = value);
        return applied;

        void ApplyString(string name, Action<string> set)
        {
            string? value = environment(name);
            if (!string.IsNullOrWhiteSpace(value)) { set(value); applied.Add(name); }
        }
        void ApplyBackend(string name, Action<ServerBackend> set)
        {
            if (Enum.TryParse(environment(name), ignoreCase: true, out ServerBackend value) && Enum.IsDefined(value)) { set(value); applied.Add(name); }
        }
        void ApplyInt(string name, Func<int, bool> valid, Action<int> set)
        {
            if (int.TryParse(environment(name), out int value) && valid(value)) { set(value); applied.Add(name); }
        }
        void ApplyLong(string name, Func<long, bool> valid, Action<long> set)
        {
            if (long.TryParse(environment(name), out long value) && valid(value)) { set(value); applied.Add(name); }
        }
        void ApplyDouble(string name, Func<double, bool> valid, Action<double> set)
        {
            if (double.TryParse(environment(name), NumberStyles.Float, CultureInfo.InvariantCulture, out double value) && valid(value))
            { set(value); applied.Add(name); }
        }
        void ApplyFlag(string name, Action<bool> set)
        {
            string? value = environment(name);
            if (value == "1" || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase)) { set(true); applied.Add(name); }
            else if (value == "0" || string.Equals(value, "false", StringComparison.OrdinalIgnoreCase)) { set(false); applied.Add(name); }
        }
        void ApplyEnabled(string name, Action set)
        {
            string? value = environment(name);
            if (value == "1" || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase)) { set(); applied.Add(name); }
        }
    }
}

/// <summary>Process-lifetime receipt of valid legacy environment overrides applied by the host.
/// Values are intentionally never retained: they can include filesystem paths or deployment data.</summary>
public sealed class ServerEnvironmentOverrideReceipt
{
    private string[] _names = [];

    public IReadOnlyList<string> Names => Volatile.Read(ref _names);

    public void Record(IEnumerable<string> names) =>
        Volatile.Write(ref _names, [.. names.Order(StringComparer.Ordinal)]);
}
