using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Audio.MossTts;

/// <summary>
/// Native C# port of MOSS-TTS-Nano's local frame decoder forward pass, from
/// `examples/audio.cpp/src/models/moss/moss_tts_nano/local_frame_decoder.cpp`'s `TextGraph`/
/// `AudioGraph`/`generate_frame` (not guessed). Given one frame's global-transformer hidden state,
/// autoregressively produces: (1) a text-side choice between continuing the assistant audio turn
/// (`audio_assistant_slot_token_id`) or ending it (`audio_end_token_id`) -- an end choice means
/// generation for this utterance is finished; (2) if continuing, that frame's 16 RVQ
/// audio-codebook tokens, one at a time, each conditioned on [global hidden, text embedding, the
/// SAME frame's already-decoded earlier codebooks] through the shared local transformer (RoPE
/// positions reset to 0.. for each per-codebook run, matching the reference's `AudioGraph`, NOT
/// the frame's position in the overall sequence).
///
/// <para><b>Update, 2026-09-07</b>: real temperature/top-k/top-p sampling for the per-codebook
/// audio tokens is now wired via an optional <see cref="SamplingParams"/>, reusing this
/// codebase's existing `OpenTail.Stingray.Engine.Sampler` (same real HF-style formula the
/// reference's own `HfSampler` implements: temperature scaling, top-k, softmax, top-p) --
/// `options: null` (the default everywhere this was already called) preserves the exact previous
/// argmax-only behavior byte-for-byte. The text-side 2-way choice (<see cref="PredictTextChoice"/>)
/// is drawn as in the reference when a random source is given, at its temperature of 1.5.</para>
/// </summary>
public static class MossTtsLocalFrameDecoder
{
    /// <summary>The reference's temperature for the choice between going on and ending.</summary>
    private const double TextTemperature = 1.5;

    /// <summary>
    /// Runs the text-side sub-decision for one frame: returns
    /// <see cref="MossTtsGlobalTransformerWeights.AudioAssistantSlotTokenId"/> (continue) or
    /// <see cref="MossTtsGlobalTransformerWeights.AudioEndTokenId"/> (stop), by argmax over just
    /// those two candidate logits, or drawn between them when <paramref name="rng"/> is given.
    /// </summary>
    public static unsafe int PredictTextChoice(
        MossTtsGlobalTransformerWeights g,
        MossTtsLocalTransformerWeights l,
        float[] globalHidden,
        Random? rng = null)
    {
        var hiddenOut = MossTtsGlobalTransformer.RunTransformerStack(
            [globalHidden],
            l.Layers,
            l.FinalNormWeight,
            l.FinalNormBias);

        const int dim = MossTtsGlobalTransformerWeights.HiddenDim;
        int assistantIdx = MossTtsGlobalTransformerWeights.AudioAssistantSlotTokenId;
        int endIdx = MossTtsGlobalTransformerWeights.AudioEndTokenId;

        float assistantLogit;
        float endLogit;
        fixed (float* h = hiddenOut[0], w = g.TextLmHeadWeight)
        {
            assistantLogit = SimdKernels.DotF32(h, w + (long)assistantIdx * dim, dim);
            endLogit = SimdKernels.DotF32(h, w + (long)endIdx * dim, dim);
        }

        bool goesOn = rng is null ? assistantLogit >= endLogit : rng.NextDouble() * (1 + Math.Exp((endLogit - assistantLogit) / TextTemperature)) < 1;
        return goesOn
            ? MossTtsGlobalTransformerWeights.AudioAssistantSlotTokenId
            : MossTtsGlobalTransformerWeights.AudioEndTokenId;
    }

    /// <summary>
    /// Generates one frame's <paramref name="activeCodebooks"/> RVQ tokens (greedy or sampled), or returns
    /// null if the text-side choice was to end generation (matches the reference's empty-vector
    /// stop signal).
    /// </summary>
    public static int[]? GenerateFrame(
        MossTtsGlobalTransformerWeights g,
        MossTtsLocalTransformerWeights l,
        float[] globalHidden,
        int activeCodebooks,
        SamplingParams? options = null,
        Random? rng = null,
        MossTtsGlobalKvCache? localCache = null)
    {
        if (activeCodebooks <= 0 || activeCodebooks > MossTtsGlobalTransformerWeights.NumCodebooks)
            throw new ArgumentOutOfRangeException(nameof(activeCodebooks));

        int bestText = PredictTextChoice(g, l, globalHidden, options is null ? null : rng);
        if (bestText == MossTtsGlobalTransformerWeights.AudioEndTokenId)
            return null;

        var frame = new int[MossTtsGlobalTransformerWeights.NumCodebooks];
        Array.Fill(frame, MossTtsGlobalTransformerWeights.AudioPadTokenId);

        var textEmb = MossTtsGlobalTransformer.EmbedRow(g.TextEmbedding, bestText, MossTtsGlobalTransformerWeights.HiddenDim);

        localCache ??= new MossTtsGlobalKvCache(maxCapacity: MossTtsGlobalTransformerWeights.NumCodebooks + 4, numLayers: l.Layers.Length);
        localCache.Length = 0;

        float[] lastHidden = MossTtsGlobalTransformer.ForwardPrefillRows([globalHidden, textEmb], l.Layers, l.FinalNormWeight, l.FinalNormBias, localCache);

        for (int q = 0; q < activeCodebooks; q++)
        {
            if (q > 0)
            {
                var prevAudioEmb = MossTtsGlobalTransformer.EmbedRow(g.AudioEmbeddings[q - 1], frame[q - 1], MossTtsGlobalTransformerWeights.HiddenDim);
                lastHidden = MossTtsGlobalTransformer.ForwardStepRow(prevAudioEmb, l.Layers, l.FinalNormWeight, l.FinalNormBias, localCache);
            }

            int codebookSize = MossTtsGlobalTransformerWeights.AudioCodebookSize;
            var logits = MossTtsGlobalTransformer.Linear(
                lastHidden, l.AudioLmHeads[q], bias: [],
                MossTtsGlobalTransformerWeights.HiddenDim, codebookSize);

            int best;
            if (options is null)
            {
                best = 0;
                for (int i = 1; i < logits.Length; i++)
                    if (logits[i] > logits[best]) best = i;
            }
            else
            {
                best = Sampler.Sample(logits, options, rng);
            }

            frame[q] = best;
        }

        return frame;
    }
}
