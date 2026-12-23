namespace OpenTail.Stingray.Audio.Parler;

/// <summary>
/// Real self-/cross-attention KV cache split for Parler-TTS's decoder, matching the real
/// `EncoderDecoderCache(self_attention_cache, cross_attention_cache)` architecture confirmed from
/// the real `huggingface/parler-tts` `modeling_parler_tts.py`/`_get_cache` (see
/// docs/audio-review-progress.md's Parler-TTS generation-loop section for the full derivation).
///
/// <para><b>Self-attention cache grows every step</b> (recomputed from the current decoder hidden
/// state and appended). <b>Cross-attention cache is built exactly once per layer</b>, projected
/// from the T5 encoder's fixed output the first time it's needed, then reused unchanged for every
/// subsequent decode step -- its sequence length is the encoder's length, not the decoder's, and
/// never grows.</para>
/// </summary>
public sealed class ParlerDecoderKvCache
{
    internal readonly HeadKvCache[] Self;
    internal readonly HeadKvCache?[] Cross;

    public ParlerDecoderKvCache(int numLayers)
    {
        Self = new HeadKvCache[numLayers];
        Cross = new HeadKvCache?[numLayers];
        for (int i = 0; i < numLayers; i++) Self[i] = new HeadKvCache(ParlerDecoderWeights.NumHeads, ParlerDecoderWeights.HiddenDim / ParlerDecoderWeights.NumHeads);
    }

    public int SelfLength(int layer) => Self[layer].Count;
    public bool CrossBuilt(int layer) => Cross[layer] is not null;
}
