using static OpenTail.Stingray.Audio.Zonos.ZonosWeights;

namespace OpenTail.Stingray.Audio.Zonos;

/// <summary>
/// Draws the next ten codes. In this order: what cannot follow is left out, codes of the last 96 frames lose ground in the first six codebooks, temperature, the 80 likeliest, and of those the
/// likeliest until 69% of the chance is in. Settings and order are those of audio.cpp's <c>zonos3/sampler.cpp</c>, which has them from the makers.
/// </summary>
internal sealed class ZonosSampler(Random rng, float temperature = 0.75f)
{
    private const int TopK = 80, Window = 96, PenalisedBooks = 6;
    private const float TopP = 0.69f, Penalty = 2.4f;

    private readonly List<int>[] _history = [.. Enumerable.Range(0, PenalisedBooks).Select(_ => new List<int>())];
    private readonly float[] _scores = new float[Codebooks * AudioVocab];
    private int _frames;

    /// <param name="scores">[codebook, code].</param>
    /// <param name="started">Codebooks from here on have not begun; they get the pad code.</param>
    public int[] Next(float[] scores, int started)
    {
        int books = Math.Min(started, Codebooks);
        var codes = new int[Codebooks];
        Array.Fill(codes, AudioPad);
        if (temperature <= 0f)
            for (int c = 0; c < books; c++) codes[c] = TensorPrimitives.IndexOfMax(Allowed(scores, c));
        else
        {
            var likeliest = new (int[] Codes, double[] Chances)[books];
            SimdKernels.ParallelForCapped(0, books, c => likeliest[c] = TopKSampler.Likeliest(Allowed(scores, c), temperature, TopK));
            for (int c = 0; c < books; c++) codes[c] = Draw(likeliest[c].Codes, likeliest[c].Chances);
        }
        for (int c = 0; c < PenalisedBooks; c++)
        {
            _history[c].Add(codes[c]);
            if (_history[c].Count > Window) _history[c].RemoveAt(0);
        }
        _frames++;
        return codes;
    }

    /// <summary>The scores of one codebook without what cannot follow, and with less for what was said lately.</summary>
    private ReadOnlySpan<float> Allowed(float[] scores, int book)
    {
        ReadOnlySpan<float> given = scores.AsSpan(book * AudioVocab, AudioVocab);
        var allowed = _scores.AsSpan(book * AudioVocab, AudioVocab);
        given.CopyTo(allowed);
        allowed[AudioPad] = float.NegativeInfinity;
        if (_frames < book) allowed[EndId] = float.NegativeInfinity;
        if (book < PenalisedBooks)
            foreach (int code in _history[book])
                if (code < CodebookSize) allowed[code] = given[code] > 0 ? given[code] / Penalty : given[code] * Penalty;
        return allowed;
    }

    private int Draw(int[] codes, double[] chances)
    {
        double before = 0;
        int kept = 0;
        while (kept < codes.Length && before <= TopP) before += chances[kept++];
        double r = rng.NextDouble() * before;
        for (int i = 0; i < kept - 1; i++)
            if ((r -= chances[i]) < 0) return codes[i];
        return codes[kept - 1];
    }
}
