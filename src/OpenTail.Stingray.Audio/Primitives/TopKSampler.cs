namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>Draws the next token from a network's scores.</summary>
internal static class TopKSampler
{
    /// <summary>Samples an index with temperature and optional top-k (the likeliest first), as torch's multinomial over the kept logits.</summary>
    internal static int Sample(ReadOnlySpan<float> logits, float temperature, int topK, Random rng)
    {
        int[] candidates;
        if (topK > 0 && topK < logits.Length)
        {
            // The queue holds the best so far, the least of them on top: one comparison for most of the ten thousand.
            var best = new PriorityQueue<int, float>(topK);
            for (int i = 0; i < topK; i++) best.Enqueue(i, logits[i]);
            best.TryPeek(out _, out float least);
            for (int i = topK; i < logits.Length; i++)
                if (logits[i] > least)
                {
                    best.EnqueueDequeue(i, logits[i]);
                    best.TryPeek(out _, out least);
                }
            candidates = new int[topK];
            for (int i = topK - 1; i >= 0; i--) candidates[i] = best.Dequeue();
        }
        else candidates = [.. Enumerable.Range(0, logits.Length)];

        double max = double.NegativeInfinity;
        foreach (int c in candidates) max = Math.Max(max, logits[c] / temperature);
        var weights = new double[candidates.Length];
        double total = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            weights[i] = Math.Exp(logits[candidates[i]] / temperature - max);
            total += weights[i];
        }
        double r = rng.NextDouble() * total;
        double acc = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            acc += weights[i];
            if (r < acc) return candidates[i];
        }
        return candidates[^1];
    }
}
