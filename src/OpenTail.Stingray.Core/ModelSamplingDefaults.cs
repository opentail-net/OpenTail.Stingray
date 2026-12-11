using System.Globalization;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Sampling defaults a GGUF ships in its <c>general.sampling.*</c> keys (temp, top_k, top_p, min_p, penalty_repeat), e.g.
/// the Qwen4 files carry the model card's thinking preset (temperature 1.0, top_k 20, top_p 0.95). llama.cpp applies them
/// to every sampler the user did not set (common/common.cpp <c>common_init_sampler_from_model</c>); the CLI and the
/// server do the same with these values. A key that is absent or does not parse is null.
/// </summary>
public sealed record ModelSamplingDefaults(float? Temperature, int? TopK, float? TopP, float? MinP, float? RepeatPenalty)
{
    /// <summary>True when the file gave none of the values.</summary>
    public bool IsEmpty => Temperature is null && TopK is null && TopP is null && MinP is null && RepeatPenalty is null;

    /// <summary>Reads the <c>general.sampling.*</c> keys from GGUF metadata.</summary>
    public static ModelSamplingDefaults FromMetadata(IReadOnlyDictionary<string, object> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        return new ModelSamplingDefaults(
            Float(metadata, "general.sampling.temp"),
            Int(metadata, "general.sampling.top_k"),
            Float(metadata, "general.sampling.top_p"),
            Float(metadata, "general.sampling.min_p"),
            Float(metadata, "general.sampling.penalty_repeat"));
    }

    private static float? Float(IReadOnlyDictionary<string, object> md, string key)
    {
        if (!md.TryGetValue(key, out var v) || v is null) return null;
        return v switch
        {
            float f => f,
            double d => (float)d,
            int i => i,
            uint u => u,
            long l => l,
            string s when float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var p) => p,
            _ => null,
        };
    }

    private static int? Int(IReadOnlyDictionary<string, object> md, string key)
    {
        if (!md.TryGetValue(key, out var v) || v is null) return null;
        return v switch
        {
            int i => i,
            uint u when u <= int.MaxValue => (int)u,
            long l when l is >= int.MinValue and <= int.MaxValue => (int)l,
            ulong ul when ul <= int.MaxValue => (int)ul,
            float f => (int)f,
            double d => (int)d,
            string s when int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out var p) => p,
            _ => null,
        };
    }

    /// <summary>A one-line description of the values present, for a load log line.</summary>
    public override string ToString()
    {
        var parts = new List<string>();
        if (Temperature is { } t) parts.Add(FormattableString.Invariant($"temp {t}"));
        if (TopK is { } k) parts.Add(FormattableString.Invariant($"top_k {k}"));
        if (TopP is { } p) parts.Add(FormattableString.Invariant($"top_p {p}"));
        if (MinP is { } m) parts.Add(FormattableString.Invariant($"min_p {m}"));
        if (RepeatPenalty is { } r) parts.Add(FormattableString.Invariant($"repeat penalty {r}"));
        return string.Join(", ", parts);
    }
}
