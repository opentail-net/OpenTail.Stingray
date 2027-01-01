namespace OpenTail.Stingray.Audio.Citrinet;

/// <summary>What Citrinet's network says, as words.</summary>
public static class CitrinetAsr
{
    /// <summary>
    /// The likeliest class of each row of <paramref name="logits"/> [rows, <paramref name="classes"/>], repeats counted once and the blank left out: <c>greedy_ctc_ids</c> in audio.cpp's
    /// <c>citrinet_asr/runtime.cpp</c>.
    /// </summary>
    public static int[] GreedyCtcIds(ReadOnlySpan<float> logits, int classes, int blankId)
    {
        var ids = new List<int>();
        for (int previous = -1; logits.Length >= classes; logits = logits[classes..])
        {
            int best = TensorPrimitives.IndexOfMax(logits[..classes]);
            if (best != previous && best != blankId) ids.Add(best);
            previous = best;
        }
        return [.. ids];
    }
}
