using System.Globalization;

namespace OpenTail.Stingray.Server;

/// <summary>
/// Applies the server host's legacy <c>STINGRAY_*</c> overrides after configuration binding.
/// Keeping this in one tested resolver makes the effective precedence explicit:
/// environment values that parse successfully win over the already-bound options.
/// </summary>
public static class ServerEnvironmentOverrides
{
    public static IReadOnlyList<string> Apply(OpenTailStingrayServerOptions options,
        Func<string, string?> environment)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(environment);
        var applied = new List<string>();

        ApplyString("STINGRAY_MODEL", value => options.ModelPath = value);
        ApplyString("STINGRAY_MMPROJ", value => options.MmprojPath = value);
        ApplyString("STINGRAY_IMAGE_MODEL", value => options.ImageModelPath = value);
        ApplyInt("STINGRAY_MAX_BATCH", value => value > 0, value => options.MaxBatchSize = value);
        ApplyInt("STINGRAY_MAX_QUEUE", value => value >= 0, value => options.MaxQueuedRequests = value);
        ApplyInt("STINGRAY_MAX_CONCURRENT", value => value > 0, value => options.MaxConcurrentRequests = value);
        // -1 selects the automatic chunk size (PrefillChunkTokens contract).
        ApplyInt("STINGRAY_PREFILL_CHUNK", value => value >= -1, value => options.PrefillChunkTokens = value);
        // 0 = automatic budget, negative = unlimited, positive = explicit MiB (KvBudgetMb contract).
        ApplyLong("STINGRAY_KV_BUDGET_MB", _ => true, value => options.KvBudgetMb = value);
        ApplyLong("STINGRAY_PREFIX_CACHE_MB", _ => true, value => options.PrefixCacheMb = value);
        ApplyLong("STINGRAY_PREFILL_DEQUANT_MB", _ => true, value => options.PrefillDequantCacheMb = value);

        string? backend = environment("STINGRAY_BACKEND");
        if (!string.IsNullOrWhiteSpace(backend)
            && Enum.TryParse(backend, ignoreCase: true, out ServerBackend selectedBackend)
            && Enum.IsDefined(selectedBackend))
        {
            options.Backend = selectedBackend;
            applied.Add("STINGRAY_BACKEND");
        }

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
