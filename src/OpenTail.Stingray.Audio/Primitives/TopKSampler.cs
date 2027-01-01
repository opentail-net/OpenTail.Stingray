namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>Draws the next token from a network's scores.</summary>
internal static class TopKSampler
{
    /// <summary>Samples an index with temperature and optional top-k (the likeliest first), as torch's multinomial over the kept logits.</summary>
    internal static int Sample(ReadOnlySpan<float> logits, float temperature, int topK, Random rng)
    {
        var (candidates, chances) = Likeliest(logits, temperature, topK);
        double r = rng.NextDouble();
        double acc = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            acc += chances[i];
            if (r < acc) return candidates[i];
        }
        return candidates[^1];
    }

    /// <summary>Draws from the likeliest indices that together reach <paramref name="topP"/>, as Hugging Face's top_p. Temperature 0 takes the likeliest.</summary>
    internal static int SampleNucleus(ReadOnlySpan<float> logits, float temperature, float topP, Random rng)
    {
        if (temperature <= 0) return TensorPrimitives.IndexOfMax(logits);
        float[] chances = new float[logits.Length];
        TensorPrimitives.Subtract(logits, TensorPrimitives.Max(logits), chances); // or the exponentials overflow
        TensorPrimitives.Divide(chances, temperature, chances);
        TensorPrimitives.SoftMax(chances, chances);
        // All chances below this one add up to less than what is left out, so only the others need sorting.
        float least = (1 - topP) / chances.Length;
        var kept = new List<(float Chance, int Index)>();
        for (int i = 0; i < chances.Length; i++)
            if (chances[i] >= least && chances[i] > 0) kept.Add((chances[i], i));
        kept.Sort(static (a, b) => a.Chance != b.Chance ? b.Chance.CompareTo(a.Chance) : a.Index.CompareTo(b.Index));
        double sum = 0;
        int count = 0;
        while (count < kept.Count && sum < topP) sum += kept[count++].Chance;
        double r = rng.NextDouble() * sum, passed = 0;
        for (int i = 0; i < count; i++)
        {
            passed += kept[i].Chance;
            if (r < passed) return kept[i].Index;
        }
        return kept[count - 1].Index;
    }

    /// <summary>The <paramref name="topK"/> likeliest indices, the likeliest first, and their chances, which add up to 1. With 0 all of them, in their own order.</summary>
    internal static (int[] Indices, double[] Chances) Likeliest(ReadOnlySpan<float> logits, float temperature, int topK)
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
        for (int i = 0; i < weights.Length; i++) weights[i] /= total;
        return (candidates, weights);
    }
}
