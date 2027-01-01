using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Audio.AudioGen;

/// <summary>
/// Weight loader for AudioGen's decoder-only LM, from the real native AudioCraft checkpoint
/// converted to safetensors (`audiogen-medium-lm.safetensors`, tensor names preserved verbatim
/// from the real `state_dict.bin`'s `best_state` dict -- see
/// docs/done/063-audiogen-implementation-plan.md for the conversion). Unlike MusicGen's HF-remapped
/// checkpoint, this is native AudioCraft `StreamingTransformerLayer` naming: FUSED
/// `in_proj_weight` (`[3*dim, dim]`, Q/K/V concatenated in that order -- confirmed from the real
/// `audiocraft.modules.transformer` source) for BOTH self- and cross-attention, `linear1`/`linear2`
/// FFN (no bias -- real config `bias_ff: false`/`bias_attn: false`/`bias_proj: false`), and
/// `norm1`/`norm_cross`/`norm2` LayerNorms (WITH bias -- real `nn.LayerNorm` always carries one).
/// One embedding table AND one output head per codebook (`emb.{q}`/`linears.{q}`), same convention
/// as MusicGen. No `enc_to_dec_proj` -- the analogous role is played directly by
/// `condition_provider.conditioners.description.output_proj` (WITH bias, unlike MusicGen's).
/// </summary>
public sealed class AudioGenTransformerWeights
{
    /// <summary>The network, in the form it shares with MusicGen.</summary>
    internal AudiocraftLmModel Lm { get; }

    /// <param name="precision">How the matrices are stored; null is <see cref="AudiocraftLmModel.Precision"/>. The checkpoint has <see cref="DensePrecision.F16"/>.</param>
    public AudioGenTransformerWeights(SafetensorsLoader loader, DensePrecision? precision = null)
    {
        DensePrecision stored = precision ?? AudiocraftLmModel.Precision;
        const int hidden = AudioGenConfig.HiddenSize, inner = AudioGenConfig.FfnDim;
        const string text = "condition_provider.conditioners.description.output_proj.";
        DenseMatrix Matrix(string name, int outDim, int inDim) => DenseMatrix.Create(loader.ReadF32(name + ".weight"), outDim, inDim, stored);

        Lm = new AudiocraftLmModel
        {
            Hidden = hidden,
            NumHeads = AudioGenConfig.NumHeads,
            HeadDim = AudioGenConfig.HeadDim,
            FfnDim = inner,
            TextDim = AudioGenConfig.TextDModel,
            CodebookSize = AudioGenConfig.CodebookSize,
            Layers = [.. Enumerable.Range(0, AudioGenConfig.NumLayers).Select(i =>
            {
                string p = $"transformer.layers.{i}.";
                float[] self = loader.ReadF32(p + "self_attn.in_proj_weight"), cross = loader.ReadF32(p + "cross_attention.in_proj_weight"); // the rows of Q, then of K, then of V
                DenseMatrix Part(float[] fused, int part) => DenseMatrix.Create(fused.AsSpan(part * hidden * hidden, hidden * hidden).ToArray(), hidden, hidden, stored);
                return new AudiocraftLmLayer
                {
                    SelfQ = Part(self, 0),
                    SelfK = Part(self, 1),
                    SelfV = Part(self, 2),
                    SelfO = Matrix(p + "self_attn.out_proj", hidden, hidden),
                    SelfNormWeight = loader.ReadF32(p + "norm1.weight"),
                    SelfNormBias = loader.ReadF32(p + "norm1.bias"),
                    CrossQ = Part(cross, 0),
                    CrossK = Part(cross, 1),
                    CrossV = Part(cross, 2),
                    CrossO = Matrix(p + "cross_attention.out_proj", hidden, hidden),
                    CrossNormWeight = loader.ReadF32(p + "norm_cross.weight"),
                    CrossNormBias = loader.ReadF32(p + "norm_cross.bias"),
                    Fc1 = Matrix(p + "linear1", inner, hidden),
                    Fc2 = Matrix(p + "linear2", hidden, inner),
                    FfnNormWeight = loader.ReadF32(p + "norm2.weight"),
                    FfnNormBias = loader.ReadF32(p + "norm2.bias"),
                };
            })],
            EmbedTokens = [.. Enumerable.Range(0, AudioGenConfig.NumCodebooks).Select(q => loader.ReadF32($"emb.{q}.weight"))],
            OutNormWeight = loader.ReadF32("out_norm.weight"),
            OutNormBias = loader.ReadF32("out_norm.bias"),
            LmHeads = [.. Enumerable.Range(0, AudioGenConfig.NumCodebooks).Select(q => Matrix($"linears.{q}", AudioGenConfig.CodebookSize, hidden))],
            TextProj = Matrix(text[..^1], hidden, AudioGenConfig.TextDModel),
            TextProjBias = loader.ReadF32(text + "bias"),
            AddPosition = (x, position) => AudioGenTransformer.AddSinusoidalPositionEmbedding(x, position, hidden),
        };
    }
}
