namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>How loud a voice leaves its pipeline, and how its last sound ends.</summary>
public static class SpeechLevel
{
    /// <summary>A quiet clip, one whose loudest value is under 0.8, is raised until that value is 0.85. Others stay as they are.</summary>
    public static void RaiseQuiet(Span<float> pcm)
    {
        float peak = 0f;
        foreach (float sample in pcm) peak = MathF.Max(peak, MathF.Abs(sample));
        if (peak is > 1e-4f and < 0.8f) TensorPrimitives.Multiply(pcm, 0.85f / peak, pcm);
    }

    /// <summary>
    /// The end of a clip whose model stops at the last sound: that sound in full, 5 ms down to zero so that it does not click, and a short silence after it. A longer fade eats the
    /// last consonant (Parler's did, 2026-12-27).
    /// </summary>
    public static float[] End(ReadOnlySpan<float> pcm, int sampleRate)
    {
        if (pcm.IsEmpty) return [];
        var ended = new float[pcm.Length + sampleRate * 3 / 20];
        pcm.CopyTo(ended);
        int fade = Math.Min(sampleRate / 200, pcm.Length);
        for (int i = 0; i < fade; i++) ended[pcm.Length - fade + i] *= 0.5f * (1f + MathF.Cos(MathF.PI * (i + 1) / fade));
        return ended;
    }

    /// <summary>
    /// The speech in a clip whose model is slow to begin (Dia) or runs on after its last word (Bark): silence, and at times the beginning of some new sound that is cut off at once. A sound of
    /// at most 0.2 s that comes after half a second of silence or more and lasts to the very end is dropped, silence is kept for 0.2 s before and after, and then <see cref="End"/>.
    /// </summary>
    public static float[] Trim(ReadOnlySpan<float> pcm, int sampleRate)
    {
        const int silence = 25, scrap = 10; // blocks of 20 ms
        int block = sampleRate / 50, blocks = pcm.Length / block;
        if (blocks == 0) return End(pcm, sampleRate);
        var energy = new float[blocks];
        for (int i = 0; i < blocks; i++) energy[i] = TensorPrimitives.SumOfSquares(pcm.Slice(i * block, block));
        float quiet = energy.Max() * 1e-4f; // 40 dB below the loudest
        int last = Array.FindLastIndex(energy, e => e > quiet);
        if (last < 0) return End(pcm, sampleRate);
        if (last >= blocks - 2)
        {
            int before = Array.FindLastIndex(energy, last, e => e <= quiet);
            int word = before < 0 ? -1 : Array.FindLastIndex(energy, before, e => e > quiet);
            if (word >= 0 && before - word >= silence && last - before <= scrap) last = word;
        }
        int from = Math.Max(0, Array.FindIndex(energy, e => e > quiet) * block - sampleRate / 5);
        return End(pcm[from..Math.Min(pcm.Length, (last + 1) * block + sampleRate / 5)], sampleRate);
    }
}
