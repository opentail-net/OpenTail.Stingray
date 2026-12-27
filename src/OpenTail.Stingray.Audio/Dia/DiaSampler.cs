namespace OpenTail.Stingray.Audio.Dia;

/// <summary>
/// Classifier-free guidance and token sampling for one Dia audio frame. Follows the reference's <c>_decoder_step</c> and
/// <c>_sample_next_token</c> in <c>nari-labs/dia</c> <c>dia/model.py</c>, in the same order: CFG, a top-k filter that picks
/// which conditional logits survive, the EOS and PAD masks, then temperature, the channel-0 EOS rule, top-k again, top-p,
/// and a draw. One thing is added: when the text is over (<see cref="IsOver"/>). The random draw uses the caller's <see cref="Random"/>, so a seed fixes the output, though not to torch's bits.
/// </summary>
public static class DiaSampler
{
    private const int Channels = DiaArchitecture.Channels;
    private const int Vocab = DiaArchitecture.AudioVocab;
    private const int Eos = DiaArchitecture.EosToken;

    /// <summary>
    /// Picks one token per channel from the [2, 9, 1028] logits of one step (see <see cref="DiaNetwork.DecodeStep"/>).
    /// </summary>
    public static int[] SampleFrame(ReadOnlySpan<float> logits, Random rng, float cfgScale, float temperature, float topP, int topK)
    {
        ArgumentNullException.ThrowIfNull(rng);
        int stride = Channels * Vocab;
        if (logits.Length < 2 * stride)
            throw new ArgumentException("Expected 2 branches of 9 channels of 1028 logits.", nameof(logits));

        var uncond = logits.Slice(0, stride);
        var cond = logits.Slice(stride, stride);
        var pred = new int[Channels];
        var cfg = new float[Vocab];
        var row = new float[Vocab];

        for (int c = 0; c < Channels; c++)
        {
            var u = uncond.Slice(c * Vocab, Vocab);
            var k = cond.Slice(c * Vocab, Vocab);
            for (int v = 0; v < Vocab; v++)
                cfg[v] = k[v] + cfgScale * (k[v] - u[v]);

            if (c == 0 && IsOver(cfg, k))
            {
                pred[c] = Eos;
                continue;
            }

            // The top-k is chosen on the guided logits, and the conditional logits are kept for those indices.
            bool[] keep = TopKMask(cfg, topK);
            for (int v = 0; v < Vocab; v++)
                row[v] = keep[v] ? k[v] : float.NegativeInfinity;

            // Audio ids above EOS are never valid; EOS is valid only in channel 0.
            for (int v = Eos + 1; v < Vocab; v++)
                row[v] = float.NegativeInfinity;
            if (c > 0)
                row[Eos] = float.NegativeInfinity;

            pred[c] = SampleRow(row, rng, temperature, topP, topK);
        }
        return pred;
    }

    /// <summary>
    /// Whether the text has been said. The reference ends only when the end is the likeliest without guidance. The model often misses that moment, and babbles or drones on for seconds. With
    /// guidance, which asks for what the text calls for, the end comes first from about 0.1 s after the last word on, and never before in the clips that were traced (2026-12-27). It must also be
    /// among the likely ones without guidance, or the end of the last word could be lost.
    /// </summary>
    internal static bool IsOver(ReadOnlySpan<float> guided, ReadOnlySpan<float> conditional)
    {
        const int likely = 5;
        if (guided[..Eos].ContainsAnyExceptInRange(float.NegativeInfinity, guided[Eos])) return false;
        int before = 0;
        foreach (float logit in conditional[..Eos])
            if (logit > conditional[Eos]) before++;
        return before < likely;
    }

    /// <summary>One channel's draw after the masks above. Works on a copy of <paramref name="logits"/> in place.</summary>
    internal static int SampleRow(float[] logits, Random rng, float temperature, float topP, int topK)
    {
        if (temperature == 0f)
            return Argmax(logits);

        for (int v = 0; v < logits.Length; v++)
            logits[v] /= temperature;

        // Channel-0 EOS rule (applies to every row, as in the reference): if EOS is the best token, only EOS remains;
        // otherwise EOS is removed.
        if (Argmax(logits) != Eos)
            logits[Eos] = float.NegativeInfinity;
        else
            for (int v = 0; v < Eos; v++)
                logits[v] = float.NegativeInfinity;

        if (topK > 0)
        {
            bool[] keep = TopKMask(logits, topK);
            for (int v = 0; v < logits.Length; v++)
                if (!keep[v]) logits[v] = float.NegativeInfinity;
        }

        if (topP < 1f)
            ApplyTopP(logits, topP);

        return Draw(logits, rng);
    }

    /// <summary>Nucleus filter: removes a token when the cumulative probability of the tokens before it, in descending order, exceeds topP.</summary>
    private static void ApplyTopP(float[] logits, float topP)
    {
        var probs = new float[logits.Length];
        Array.Copy(logits, probs, logits.Length);
        DiaNetwork.Softmax(probs);

        var order = new int[logits.Length];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) => probs[b].CompareTo(probs[a]));

        float cumulative = 0f;
        float previous = 0f;
        for (int rank = 0; rank < order.Length; rank++)
        {
            int idx = order[rank];
            // Remove this token when the mass before it already exceeds topP. Rank 0 is always kept.
            if (rank > 0 && previous > topP)
                logits[idx] = float.NegativeInfinity;
            cumulative += probs[idx];
            previous = cumulative;
        }
    }

    /// <summary>Draws an index from the softmax of <paramref name="logits"/>.</summary>
    private static int Draw(float[] logits, Random rng)
    {
        var probs = new float[logits.Length];
        Array.Copy(logits, probs, logits.Length);
        DiaNetwork.Softmax(probs);
        double u = rng.NextDouble();
        double acc = 0;
        int last = 0;
        for (int v = 0; v < probs.Length; v++)
        {
            if (probs[v] <= 0f) continue;
            acc += probs[v];
            last = v;
            if (u < acc) return v;
        }
        return last;
    }

    /// <summary>True for the k largest values (ties broken by lower index). k &lt;= 0 keeps everything.</summary>
    internal static bool[] TopKMask(float[] values, int k)
    {
        var keep = new bool[values.Length];
        if (k <= 0 || k >= values.Length)
        {
            Array.Fill(keep, true);
            return keep;
        }
        var order = new int[values.Length];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(order, (a, b) =>
        {
            int cmp = values[b].CompareTo(values[a]);
            return cmp != 0 ? cmp : a.CompareTo(b);
        });
        for (int i = 0; i < k; i++)
            keep[order[i]] = true;
        return keep;
    }

    internal static int Argmax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }
}
