namespace OpenTail.Stingray.Audio.MossTts;

/// <summary>
/// Real weight loader for MOSS-TTS-Nano's "local transformer" -- a single-layer GPT2+RoPE block
/// (same architecture family as <see cref="MossTtsGlobalTransformerWeights"/>, real config:
/// `local_transformer_layers=1` in the checkpoint's `config.json`, same hidden/heads/rope_base as
/// the global transformer) that autoregressively decodes each output frame's 16 RVQ audio-codebook
/// tokens, conditioned on that frame's global-transformer hidden state -- ported from
/// `examples/audio.cpp/src/models/moss/moss_tts_nano/local_frame_decoder.cpp` (not guessed). Real
/// prefix: `model_weights/local_transformer.*`. The text/audio embedding tables and LM heads are
/// SHARED with the global transformer's tensors (`model_weights/transformer.wte.weight`,
/// `model_weights/text_lm_head.weight`, `model_weights/audio_embeddings.{q}.weight`) -- only the
/// per-codebook `model_weights/audio_lm_heads.{q}.weight` output heads are new here.
/// </summary>
public sealed class MossTtsLocalTransformerWeights
{
    public const int NumLayers = 1;

    public MossTtsGlobalTransformerLayerWeights[] Layers { get; } = new MossTtsGlobalTransformerLayerWeights[NumLayers];
    public float[] FinalNormWeight { get; }
    public float[] FinalNormBias { get; }
    public DenseMatrix[] AudioLmHeads { get; } // [NumCodebooks][AudioCodebookSize, HiddenDim]

    /// <summary>The matrices stay in the 8 bits that the file has them in.</summary>
    public MossTtsLocalTransformerWeights(AudioCppPackedTensorSource source) : this(source.GetTensor, source.GetStepMatrix)
    {
    }

    /// <summary>Test-friendly overload taking a raw name-&gt;tensor getter.</summary>
    public MossTtsLocalTransformerWeights(Func<string, float[]> get) : this(get, MossTtsGlobalTransformerLayerWeights.Floats(get))
    {
    }

    private MossTtsLocalTransformerWeights(Func<string, float[]> get, Func<string, int, int, DenseMatrix> matrix)
    {
        for (int l = 0; l < NumLayers; l++) Layers[l] = MossTtsGlobalTransformerLayerWeights.Load($"model_weights/local_transformer.h.{l}", get, matrix);

        FinalNormWeight = get("model_weights/local_transformer.ln_f.weight");
        FinalNormBias = get("model_weights/local_transformer.ln_f.bias");

        AudioLmHeads = [.. Enumerable.Range(0, MossTtsGlobalTransformerWeights.NumCodebooks).Select(q =>
            matrix($"model_weights/audio_lm_heads.{q}.weight", MossTtsGlobalTransformerWeights.AudioCodebookSize, MossTtsGlobalTransformerWeights.HiddenDim))];
    }
}
