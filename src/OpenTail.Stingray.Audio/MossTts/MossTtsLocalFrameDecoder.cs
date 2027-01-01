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
/// argmax-only behavior. The text-side 2-way choice (<see cref="ChooseText"/>)
/// is drawn as in the reference when a random source is given, at its temperature of 1.5.</para>
/// </summary>
public static class MossTtsLocalFrameDecoder
{
    /// <summary>The reference's temperature for the choice between going on and ending.</summary>
    private const double TextTemperature = 1.5;

    /// <summary>
    /// Goes on (<see cref="MossTtsGlobalTransformerWeights.AudioAssistantSlotTokenId"/>) or ends (<see cref="MossTtsGlobalTransformerWeights.AudioEndTokenId"/>): the likelier of the
    /// two after the local transformer's first row, or drawn between them when <paramref name="rng"/> is given.
    /// </summary>
    internal static int ChooseText(MossTtsGlobalTransformerWeights g, float[] hidden, Random? rng = null)
    {
        const int on = MossTtsGlobalTransformerWeights.AudioAssistantSlotTokenId, end = MossTtsGlobalTransformerWeights.AudioEndTokenId;
        float onLogit = TensorPrimitives.Dot(g.TextLmHead.Row(on), hidden), endLogit = TensorPrimitives.Dot(g.TextLmHead.Row(end), hidden);
        bool goesOn = rng is null ? onLogit >= endLogit : rng.NextDouble() * (1 + Math.Exp((endLogit - onLogit) / TextTemperature)) < 1;
        return goesOn ? on : end;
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

        using var writing = SimdKernels.ForWriting(); // the output heads too, and the pool stays awake between the rows
        // One row after another through the local transformer: the global hidden state, which decides whether the speech goes on, then the slot token, then each code.
        localCache ??= new MossTtsGlobalKvCache(maxCapacity: MossTtsGlobalTransformerWeights.NumCodebooks + 1, numLayers: l.Layers.Length);
        localCache.Length = 0;
        float[] Row(float[] x) => MossTtsGlobalTransformer.Forward(x, 1, l.Layers, l.FinalNormWeight, l.FinalNormBias, localCache);

        int text = ChooseText(g, Row([.. globalHidden]), options is null ? null : rng);
        if (text == MossTtsGlobalTransformerWeights.AudioEndTokenId)
            return null;

        const int dim = MossTtsGlobalTransformerWeights.HiddenDim;
        var frame = new int[MossTtsGlobalTransformerWeights.NumCodebooks];
        Array.Fill(frame, MossTtsGlobalTransformerWeights.AudioPadTokenId);
        for (int q = 0; q < activeCodebooks; q++)
        {
            float[] hidden = Row(q == 0 ? g.TextEmbedding.Row(text) : g.AudioEmbeddings[q - 1].AsSpan(frame[q - 1] * dim, dim).ToArray());
            float[] logits = l.AudioLmHeads[q].Apply(hidden);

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
