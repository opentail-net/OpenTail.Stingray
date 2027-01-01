using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.MusicGen;

/// <summary>
/// Weight loader for MusicGen's decoder-only LM (the actual autoregressive Transformer over
/// audio codebook tokens), from musicgen-small's own `model.safetensors`
/// (`decoder.*` prefix). Real tensor names confirmed against the checkpoint's own safetensors
/// header (2026-09-02, see docs/done/062-musicgen-implementation-plan.md) -- standard OPT/Bart-style
/// pre-norm decoder layer: separate un-biased Q/K/V/O for both self- and cross-attention, plain
/// `fc1`/`fc2` FFN (GELU, un-biased), LayerNorm (WITH bias, unlike T5's bias-free RMSNorm) before
/// each sub-block. One embedding table AND one output head PER codebook (4 of each) -- MusicGen
/// sums the 4 codebook embeddings rather than concatenating them (see
/// <see cref="MusicGenTransformer"/>), and predicts each codebook's logits independently from a
/// shared hidden state.
/// </summary>
public sealed class MusicGenTransformerWeights
{
    /// <summary>The network, in the form it shares with AudioGen.</summary>
    internal AudiocraftLmModel Lm { get; }

    /// <param name="precision">How the matrices are stored; null is <see cref="AudiocraftLmModel.Precision"/>.</param>
    public MusicGenTransformerWeights(SafetensorsLoader loader, DensePrecision? precision = null)
    {
        DensePrecision stored = precision ?? AudiocraftLmModel.Precision;
        const int hidden = MusicGenConfig.DecoderHiddenSize, inner = MusicGenConfig.DecoderFfnDim;
        const string decoder = "decoder.model.decoder.";
        DenseMatrix Matrix(string name, int outDim, int inDim) => DenseMatrix.Create(loader.ReadF32(name + ".weight"), outDim, inDim, stored);

        float[] positions = loader.ReadF32(decoder + "embed_positions.weights"); // the checkpoint's own sinusoids
        Lm = new AudiocraftLmModel
        {
            Hidden = hidden,
            NumHeads = MusicGenConfig.DecoderNumHeads,
            HeadDim = MusicGenConfig.DecoderHeadDim,
            FfnDim = inner,
            TextDim = MusicGenConfig.TextDModel,
            CodebookSize = MusicGenConfig.CodebookSize,
            Layers = [.. Enumerable.Range(0, MusicGenConfig.DecoderNumLayers).Select(i =>
            {
                string p = $"{decoder}layers.{i}.";
                return new AudiocraftLmLayer
                {
                    SelfQ = Matrix(p + "self_attn.q_proj", hidden, hidden),
                    SelfK = Matrix(p + "self_attn.k_proj", hidden, hidden),
                    SelfV = Matrix(p + "self_attn.v_proj", hidden, hidden),
                    SelfO = Matrix(p + "self_attn.out_proj", hidden, hidden),
                    SelfNormWeight = loader.ReadF32(p + "self_attn_layer_norm.weight"),
                    SelfNormBias = loader.ReadF32(p + "self_attn_layer_norm.bias"),
                    CrossQ = Matrix(p + "encoder_attn.q_proj", hidden, hidden),
                    CrossK = Matrix(p + "encoder_attn.k_proj", hidden, hidden),
                    CrossV = Matrix(p + "encoder_attn.v_proj", hidden, hidden),
                    CrossO = Matrix(p + "encoder_attn.out_proj", hidden, hidden),
                    CrossNormWeight = loader.ReadF32(p + "encoder_attn_layer_norm.weight"),
                    CrossNormBias = loader.ReadF32(p + "encoder_attn_layer_norm.bias"),
                    Fc1 = Matrix(p + "fc1", inner, hidden),
                    Fc2 = Matrix(p + "fc2", hidden, inner),
                    FfnNormWeight = loader.ReadF32(p + "final_layer_norm.weight"),
                    FfnNormBias = loader.ReadF32(p + "final_layer_norm.bias"),
                };
            })],
            EmbedTokens = [.. Enumerable.Range(0, MusicGenConfig.NumCodebooks).Select(q => loader.ReadF32($"{decoder}embed_tokens.{q}.weight"))],
            OutNormWeight = loader.ReadF32(decoder + "layer_norm.weight"),
            OutNormBias = loader.ReadF32(decoder + "layer_norm.bias"),
            LmHeads = [.. Enumerable.Range(0, MusicGenConfig.NumCodebooks).Select(q => Matrix($"decoder.lm_heads.{q}", MusicGenConfig.CodebookSize, hidden))],
            // T5's states are narrower than the decoder: they are brought to its width before any cross-attention.
            TextProj = Matrix("enc_to_dec_proj", hidden, MusicGenConfig.TextDModel),
            TextProjBias = loader.ReadF32("enc_to_dec_proj.bias"),
            AddPosition = (x, position) => TensorPrimitives.Add(x.AsSpan(0, hidden), positions.AsSpan(position * hidden, hidden), x),
        };
    }
}
