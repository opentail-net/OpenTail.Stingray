namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>Slower speech at the same pitch.</summary>
public static class SpeechPace
{
    /// <summary>
    /// The sound made <paramref name="times"/> as long (WSOLA, waveform-similarity overlap-add): pieces of 40 ms are laid half over each other, each taken from up to 10 ms before or after its
    /// place, where it best goes on from the piece before it.
    /// </summary>
    public static float[] Stretch(ReadOnlySpan<float> pcm, int sampleRate, float times)
    {
        int half = sampleRate / 50, reach = sampleRate / 100;
        if (times == 1f || pcm.Length < 4 * half) return pcm.ToArray();

        var stretched = new float[(int)(pcm.Length * (double)times)];
        var rise = new float[half];
        for (int i = 0; i < half; i++) rise[i] = 0.5f - 0.5f * MathF.Cos(MathF.PI * (i + 0.5f) / half);

        pcm[..half].CopyTo(stretched);
        int last = 0; // where the piece before was taken from
        for (int at = half; at < stretched.Length; at += half)
        {
            int goesOn = last + half; // what follows the piece before in the sound itself
            int place = (int)(at / (double)times);
            int from = goesOn + half > pcm.Length ? Math.Min(place, pcm.Length) : BestStart(pcm, pcm.Slice(goesOn, half), Math.Max(0, place - reach), Math.Min(pcm.Length - half, place + reach), place);
            for (int i = 0; i < half && at + i < stretched.Length; i++)
            {
                float before = goesOn + i < pcm.Length ? pcm[goesOn + i] : 0f, next = from + i < pcm.Length ? pcm[from + i] : 0f;
                stretched[at + i] = before + rise[i] * (next - before);
            }
            last = from;
        }
        return stretched;
    }

    private static int BestStart(ReadOnlySpan<float> pcm, ReadOnlySpan<float> goesOn, int least, int most, int place)
    {
        int best = Math.Clamp(place, 0, Math.Max(0, most));
        float likeness = 0f;
        for (int from = least; from <= most; from++)
        {
            var piece = pcm.Slice(from, goesOn.Length);
            float alike = TensorPrimitives.Dot(piece, goesOn) / MathF.Sqrt(TensorPrimitives.SumOfSquares(piece) + 1e-9f);
            if (alike > likeness) (likeness, best) = (alike, from);
        }
        return best;
    }
}
