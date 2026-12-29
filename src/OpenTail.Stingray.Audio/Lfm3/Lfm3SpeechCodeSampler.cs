namespace OpenTail.Stingray.Audio.Lfm3;

/// <summary>Three-pass MaskGIT codebook reveal and sampling for the internal LFM3 speech path.</summary>
internal static class Lfm3SpeechCodeSampler
{
    internal readonly record struct Frame(int[] Codes, bool IsEnd);

    /// <summary>
    /// Reveal four codebooks per pass. The prediction callback receives the current masks and returns
    /// [codebook, vocabulary] logits. An explicit order is useful for reference comparisons.
    /// </summary>
    internal static Frame SampleFrame(Func<int[], float[]> predict, IReadOnlyList<int[]> history, Random random,
        float temperature = 0.4f, int topK = 0, float repeatPenalty = 1.2f, int repeatWindow = 64,
        int[]? revealOrder = null)
    {
        ArgumentNullException.ThrowIfNull(predict);
        ArgumentNullException.ThrowIfNull(history);
        ArgumentNullException.ThrowIfNull(random);
        if (!float.IsFinite(temperature) || temperature < 0 || topK < 0 ||
            !float.IsFinite(repeatPenalty) || repeatPenalty <= 0 || repeatWindow < 0)
            throw new ArgumentOutOfRangeException(nameof(temperature), "Invalid speech sampling controls.");

        const int books = Lfm3SpeechDepthformer.Codebooks;
        const int vocab = Lfm3SpeechDepthformer.Vocabulary;
        int[] order = revealOrder is null ? Enumerable.Range(0, books).ToArray() : (int[])revealOrder.Clone();
        if (order.Length != books || order.Any(i => i < 0 || i >= books) || order.Distinct().Count() != books)
            throw new ArgumentException("Reveal order must be a permutation of the codebooks.", nameof(revealOrder));
        if (revealOrder is null)
            for (int i = books - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        foreach (int[] frame in history) Lfm3SpeechDepthformer.ValidateCodes(frame, allowMask: false);

        int[] codes = Enumerable.Repeat(-1, books).ToArray();
        for (int pass = 0; pass < 3; pass++)
        {
            float[] logits = predict((int[])codes.Clone());
            if (logits.Length != checked(books * vocab))
                throw new InvalidDataException("The speech depthformer returned an invalid logit shape.");
            for (int j = 0; j < 4; j++)
            {
                int book = order[pass * 4 + j];
                float[] scores = logits.AsSpan(book * vocab, vocab).ToArray();
                ApplyRepetition(scores, book, history, repeatPenalty, repeatWindow);
                codes[book] = Sample(scores, random, temperature, topK);
            }
        }
        bool end = Array.IndexOf(codes, Lfm3SpeechDepthformer.EndCode) >= 0;
        if (end) Array.Fill(codes, Lfm3SpeechDepthformer.EndCode);
        return new Frame(codes, end);
    }

    internal static void ApplyRepetition(float[] logits, int book, IReadOnlyList<int[]> history,
        float penalty, int window)
    {
        if (penalty <= 1 || window <= 0 || history.Count == 0) return;
        var seen = new bool[logits.Length];
        for (int i = Math.Max(0, history.Count - window); i < history.Count; i++)
        {
            int code = history[i][book];
            if ((uint)code >= (uint)logits.Length || seen[code]) continue;
            seen[code] = true;
            logits[code] = logits[code] > 0 ? logits[code] / penalty : logits[code] * penalty;
        }
    }

    internal static int Sample(float[] logits, Random random, float temperature, int topK)
    {
        if (logits.Length == 0 || logits.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException("Speech logits must be finite and nonempty.");
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
            if (logits[i] > logits[best]) best = i;
        if (temperature <= 0) return best;

        float threshold = float.NegativeInfinity;
        if (topK > 0 && topK < logits.Length)
        {
            float[] sorted = (float[])logits.Clone();
            Array.Sort(sorted);
            threshold = sorted[sorted.Length - topK];
        }
        var probabilities = new double[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] >= threshold)
                probabilities[i] = Math.Exp(((double)logits[i] - logits[best]) / temperature);
            sum += probabilities[i];
        }
        double draw = random.NextDouble() * sum;
        for (int i = 0; i < probabilities.Length; i++)
        {
            if (probabilities[i] == 0) continue;
            draw -= probabilities[i];
            if (draw <= 0) return i;
        }
        return logits.Length - 1;
    }
}
