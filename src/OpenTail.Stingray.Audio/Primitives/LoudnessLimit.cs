namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Turns down a voice that is louder than people expect of speech, all of it alike, so it sounds the same and only softer. The peak says little about that: a clip can stay just below full scale
/// from start to end. What counts is how loud the voice is while it speaks; pauses are left out. A voice at or below the limit is not touched.
/// </summary>
public sealed class LoudnessLimit
{
    /// <summary>
    /// -18 dB. While they speak, the example clips of the twenty voices in Bullshark lie between -14 and -28 dB, -20 in the middle, but for Fish Speech, whose narration was at -9
    /// (2026-12-27).
    /// </summary>
    public const float Loudest = 0.126f;

    private const int Block = 512;
    private const float Pause = 0.01f;

    private double _energy;
    private long _samples;
    private float _gain = 1f;

    /// <summary>Knows nothing of the voice yet, so a streamed clip begins as loud as it comes.</summary>
    public LoudnessLimit() { }

    /// <summary>For the streamed clips of a model that is loud as a rule: begins as if <paramref name="samples"/> of a voice this loud had been heard, or the first word would stand out.</summary>
    public LoudnessLimit(float expected, int samples)
    {
        (_energy, _samples) = ((double)expected * expected * samples, samples);
        _gain = Gain;
    }

    /// <summary>A whole clip, in place, by one factor.</summary>
    public static void Apply(Span<float> pcm)
    {
        var limit = new LoudnessLimit();
        limit.Listen(pcm);
        if (limit.Gain < 1f) TensorPrimitives.Multiply(pcm, limit.Gain, pcm);
    }

    /// <summary>The next part of a streamed clip, in place, by what has been heard up to its end. The factor glides from the last part's to this one's.</summary>
    public void Next(Span<float> pcm)
    {
        bool first = _samples == 0;
        Listen(pcm);
        float to = Gain, from = first ? to : _gain;
        for (int i = 0; i < pcm.Length; i++) pcm[i] *= from + (to - from) * (i + 1) / pcm.Length;
        _gain = to;
    }

    private float Gain => _samples == 0 ? 1f : Math.Min(1f, Loudest / (float)Math.Sqrt(_energy / _samples));

    private void Listen(ReadOnlySpan<float> pcm)
    {
        for (int at = 0; at < pcm.Length; at += Block)
        {
            ReadOnlySpan<float> block = pcm.Slice(at, Math.Min(Block, pcm.Length - at));
            float energy = TensorPrimitives.SumOfSquares(block);
            if (energy <= Pause * Pause * block.Length) continue;
            _energy += energy;
            _samples += block.Length;
        }
    }
}
