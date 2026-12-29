using System.Text.Json.Serialization;

namespace OpenTail.Stingray.Audio.Phonon;

/// <summary>Model-level controls for Phonon speech generation. Null values use runtime defaults.</summary>
public sealed record PhononOptions
{
    /// <summary>Flow starting-noise variance. Zero disables noise.</summary>
    [JsonPropertyName("temperature")] public float? Temperature { get; init; }
    /// <summary>Duration conditioning. Negative values speak faster, positive values slower.</summary>
    [JsonPropertyName("duration_delta")] public float? DurationDelta { get; init; }
    /// <summary>Classifier-free guidance. One disables guidance.</summary>
    [JsonPropertyName("guidance")] public float? Guidance { get; init; }
    [JsonPropertyName("max_tokens_per_chunk")] public int? MaxTokensPerChunk { get; init; }
    [JsonPropertyName("eos_threshold")] public float? EosThreshold { get; init; }
    [JsonPropertyName("flow_steps")] public int? FlowSteps { get; init; }
    /// <summary>Ignore EOS until this many audio frames have been generated per chunk.</summary>
    [JsonPropertyName("min_frames_before_eos")] public int? MinFramesBeforeEos { get; init; }
    /// <summary>Hard audio frame limit per text chunk.</summary>
    [JsonPropertyName("max_audio_frames")] public int? MaxAudioFrames { get; init; }
    [JsonPropertyName("sample")] public bool Sample { get; init; } = true;
    /// <summary>Decode on the synthesis thread. This can affect performance and repeatability.</summary>
    [JsonPropertyName("inline_decode")] public bool InlineDecode { get; init; }
    /// <summary>Normalize English text before synthesis. False passes text through unchanged.</summary>
    [JsonPropertyName("normalize_text")] public bool? NormalizeText { get; init; }

    public void Validate()
    {
        if (Temperature is float t && (!float.IsFinite(t) || t < 0)) throw new ArgumentOutOfRangeException(nameof(Temperature));
        if (DurationDelta is float d && !float.IsFinite(d)) throw new ArgumentOutOfRangeException(nameof(DurationDelta));
        if (Guidance is float g && (!float.IsFinite(g) || g < 1)) throw new ArgumentOutOfRangeException(nameof(Guidance));
        if (MaxTokensPerChunk is <= 0) throw new ArgumentOutOfRangeException(nameof(MaxTokensPerChunk));
        if (EosThreshold is float e && !float.IsFinite(e)) throw new ArgumentOutOfRangeException(nameof(EosThreshold));
        if (FlowSteps is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(FlowSteps));
        if (MinFramesBeforeEos is < 0 || MaxAudioFrames is <= 0 ||
            (MinFramesBeforeEos ?? 0) > (MaxAudioFrames ?? int.MaxValue)) throw new ArgumentOutOfRangeException(nameof(MinFramesBeforeEos));
    }
}
