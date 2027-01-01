using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.Xtts;

/// <summary>
/// Real XTTS-v2 GPT generation orchestration: builds the real prefix (conditioning latents +
/// text embeddings), then computes next-mel-token logits given the mel tokens generated so far.
/// The prefix goes through the network at once, each code after it alone, with a memory of what came before (<see cref="Primitives.HeadKvCache"/>).
/// </summary>
public static class XttsGptGenerator
{
    /// <summary>
    /// Real prefix construction (`GPT.compute_embeddings`): text is padded with
    /// [start_text_token, ...ids, stop_text_token], embedded (token+positional), and concatenated
    /// AFTER the real conditioning latents. condLatents is channel-first [ModelDim, 32] (as
    /// returned by <see cref="XttsConditioningEncoder.Encode"/>); textIds are RAW (unpadded) real
    /// tokenizer ids. Returns the prefix, token-major [PrefixLen, ModelDim].
    /// </summary>
    public static float[] BuildPrefix(XttsGptEmbeddings emb, float[] condLatents, int numCondLatents, ReadOnlySpan<int> textIds, out int prefixLen)
    {
        int dim = XttsGptWeights.ModelDim;

        var paddedText = new int[textIds.Length + 2];
        paddedText[0] = XttsGptEmbeddings.TextStartToken;
        for (int i = 0; i < textIds.Length; i++) paddedText[i + 1] = textIds[i];
        paddedText[^1] = XttsGptEmbeddings.TextStopToken;

        var textEmb = emb.EmbedText(paddedText); // token-major [paddedText.Length, dim]

        prefixLen = numCondLatents + paddedText.Length;
        var prefix = new float[prefixLen * dim];

        // condLatents is channel-first [dim, numCondLatents] -- transpose to token-major.
        for (int li = 0; li < numCondLatents; li++)
            for (int d = 0; d < dim; d++)
                prefix[li * dim + d] = condLatents[d * numCondLatents + li];

        Array.Copy(textEmb, 0, prefix, numCondLatents * dim, textEmb.Length);
        return prefix;
    }

    /// <summary>
    /// Streaming generator: yields each mel step's final-normed 1024-dim latent vector as soon as it is sampled.
    /// First latent corresponds to `start_audio_token`, followed by each generated code's latent until `stop_audio_token`.
    /// </summary>
    public static IEnumerable<(int TokenId, float[] Latent)> GenerateLatentsStream(
        XttsGptWeights trunkWeights,
        XttsGptEmbeddings emb,
        float[] prefixTokenMajor,
        int prefixLen,
        Random rng,
        SamplingParams? p = null,
        int maxTokens = XttsGptSampler.MaxAudioTokens)
    {
        p ??= XttsGptSampler.DefaultParams;
        int dim = XttsGptWeights.ModelDim;

        // The prefix (voice and text) and the start of the sound
        int startAudioToken = XttsGptEmbeddings.AudioStartToken;
        var cache = trunkWeights.Network.NewCache(prefixLen + 256);
        float[] prompt = [.. prefixTokenMajor.AsSpan(0, prefixLen * dim), .. emb.EmbedSingleMel(startAudioToken, 0)];
        float[] lastHidden = XttsGptTrunk.Prompt(trunkWeights, cache, prompt, prefixLen + 1);

        yield return (startAudioToken, emb.FinalNormOnly(lastHidden));

        var seen = new HashSet<int>();
        var distinct = new List<int>(); // in the order of their first use

        for (int step = 0; step < maxTokens; step++)
        {
            float[] logits = emb.MelLogits(lastHidden);

            // The shared Sampler's repetition penalty compounds per OCCURRENCE (llama.cpp
            // convention: pow(penalty, count)), but the real XTTS-v2 reference calls HF's
            // RepetitionPenaltyLogitsProcessor, which applies the penalty ONCE per token regardless
            // of how many times it recurs (its `scatter_` overwrites rather than compounds for
            // duplicate indices). Deduplicating history before passing it to the shared Sampler
            // makes every candidate's occurrence count 0 or 1, collapsing the compounding formula
            // to HF's idempotent one without changing the Sampler's engine-wide semantics -- found
            // by direct comparison against the real reference: with the compounding penalty, a
            // token seen many times across a stuck repetitive stretch gets an astronomically large
            // penalty (penalty^10+) that behaves nothing like the real reference's constant one.
            var samplingParams = distinct.Count > 0 ? p with { PreviousTokens = distinct } : p;
            int next = Sampler.Sample(logits, samplingParams, rng);

            if (next == XttsGptEmbeddings.AudioStopToken)
                break;

            if (seen.Add(next)) distinct.Add(next);

            // Step with the next generated token at mel position (step + 1)
            var melVec = emb.EmbedSingleMel(next, step + 1);
            lastHidden = XttsGptTrunk.Step(trunkWeights, cache, melVec);
            yield return (next, emb.FinalNormOnly(lastHidden));
        }
    }

    /// <summary>
    /// <see cref="GenerateLatentsStream"/> to the end: the codes, and what the vocoder turns into sound.
    /// </summary>
    public static (List<int> GeneratedCodes, float[] Latents) Generate(
        XttsGptWeights trunkWeights,
        XttsGptEmbeddings emb,
        float[] prefixTokenMajor,
        int prefixLen,
        Random rng,
        SamplingParams? p = null,
        int maxTokens = XttsGptSampler.MaxAudioTokens)
    {
        int dim = XttsGptWeights.ModelDim;
        var melLatentsList = new List<float[]>();
        var generated = new List<int>();

        bool isFirst = true;
        foreach (var (token, latent) in GenerateLatentsStream(trunkWeights, emb, prefixTokenMajor, prefixLen, rng, p, maxTokens))
        {
            if (isFirst)
            {
                isFirst = false;
            }
            else
            {
                generated.Add(token);
            }
            melLatentsList.Add(latent);
        }

        // Format latents: channel-first [dim, melLen]
        int melLen = melLatentsList.Count;
        var latents = new float[dim * melLen];
        for (int mi = 0; mi < melLen; mi++)
        {
            var h = melLatentsList[mi];
            for (int d = 0; d < dim; d++)
                latents[d * melLen + mi] = h[d];
        }

        return (generated, latents);
    }

    /// <summary>
    /// Real next-mel-token logits given the prefix and the mel tokens generated so far (INCLUDING
    /// the leading `start_audio_token` -- caller must include it as the first entry of
    /// `melTokensSoFar`). Recomputes the whole sequence through the trunk (see this class's own
    /// doc comment for why). Returns [NumAudioTokens] logits for the NEXT token.
    /// </summary>
    public static float[] NextMelLogits(XttsGptWeights trunkWeights, XttsGptEmbeddings emb, float[] prefixTokenMajor, int prefixLen, ReadOnlySpan<int> melTokensSoFar)
    {
        int dim = XttsGptWeights.ModelDim;
        var melEmb = emb.EmbedMel(melTokensSoFar); // token-major [melTokensSoFar.Length, dim]

        int totalT = prefixLen + melTokensSoFar.Length;
        var fullTokenMajor = new float[totalT * dim];
        Array.Copy(prefixTokenMajor, 0, fullTokenMajor, 0, prefixTokenMajor.Length);
        Array.Copy(melEmb, 0, fullTokenMajor, prefixTokenMajor.Length, melEmb.Length);

        float[] trunkOut = XttsGptTrunk.Forward(trunkWeights, fullTokenMajor, totalT);
        return emb.MelLogits(trunkOut[^dim..]);
    }
}
