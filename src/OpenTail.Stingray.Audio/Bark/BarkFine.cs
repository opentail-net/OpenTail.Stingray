using OpenTail.Stingray.Audio.PersonaPlex;

namespace OpenTail.Stingray.Audio.Bark;

/// <summary>
/// Bark fine model (stage B4): fills EnCodec codebooks 1 to 7 from the coarse codebooks. Non-causal: one forward pass over a
/// window of frames, with one embedding table per codebook (summed up to the predicted codebook) and one head per predicted
/// codebook. Port of <c>modeling_bark.py</c> <c>BarkFineModel.forward</c>, read 2026-12-18. Its LayerNorms carry biases, its
/// linear layers do not.
/// <para>Not verified against reference values (no Python here). Checked for shapes, finiteness and determinism.</para>
/// </summary>
public sealed class BarkFineModel
{
    public const int CodebooksTotal = 8;
    public const int CodebooksGiven = 1;
    public const int Vocab = 1056;

    private readonly float[][] _embeds;   // [8][1056 * 768]
    private readonly float[] _position;   // [1024 * 768]
    private readonly Block[] _blocks;
    private readonly float[] _finalNormWeight;
    private readonly float[] _finalNormBias;
    private readonly float[][] _heads;    // [7][1056 * 768]

    private sealed class Block
    {
        public required float[] Norm1W, Norm1B, Norm2W, Norm2B;   // [768]
        public required float[] AttProj;                          // [2304 * 768]
        public required float[] OutProj;                          // [768 * 768]
        public required float[] MlpIn;                            // [3072 * 768]
        public required float[] MlpOut;                           // [768 * 3072]
    }

    private BarkFineModel(float[][] embeds, float[] position, Block[] blocks, float[] normW, float[] normB, float[][] heads)
    {
        _embeds = embeds;
        _position = position;
        _blocks = blocks;
        _finalNormWeight = normW;
        _finalNormBias = normB;
        _heads = heads;
    }

    /// <summary>Loads the fine model (prefix <c>fine_acoustics.</c>) with checks on every length.</summary>
    public static BarkFineModel Load(Func<string, float[]> read, Func<string, bool> contains)
    {
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(contains);
        const int D = BarkArchitecture.Hidden;
        const string P = "fine_acoustics.";

        float[] Need(string name, int length)
        {
            if (!contains(name)) throw new InvalidDataException($"Bark checkpoint is missing tensor '{name}'.");
            float[] v = read(name);
            if (v.Length != length) throw new InvalidDataException($"Bark tensor '{name}' has {v.Length} values; expected {length}.");
            return v;
        }

        var embeds = new float[CodebooksTotal][];
        for (int c = 0; c < CodebooksTotal; c++) embeds[c] = Need($"{P}input_embeds_layers.{c}.weight", Vocab * D);
        var blocks = new Block[BarkArchitecture.Layers];
        for (int l = 0; l < blocks.Length; l++)
        {
            string p = $"{P}layers.{l}.";
            blocks[l] = new Block
            {
                Norm1W = Need(p + "layernorm_1.weight", D),
                Norm1B = Need(p + "layernorm_1.bias", D),
                Norm2W = Need(p + "layernorm_2.weight", D),
                Norm2B = Need(p + "layernorm_2.bias", D),
                AttProj = Need(p + "attn.att_proj.weight", 3 * D * D),
                OutProj = Need(p + "attn.out_proj.weight", D * D),
                MlpIn = Need(p + "mlp.in_proj.weight", BarkArchitecture.MlpHidden * D),
                MlpOut = Need(p + "mlp.out_proj.weight", D * BarkArchitecture.MlpHidden),
            };
        }
        var heads = new float[CodebooksTotal - CodebooksGiven][];
        for (int h = 0; h < heads.Length; h++) heads[h] = Need($"{P}lm_heads.{h}.weight", Vocab * D);

        return new BarkFineModel(
            embeds: embeds,
            position: Need(P + "position_embeds_layer.weight", BarkArchitecture.BlockSize * D),
            blocks: blocks,
            normW: Need(P + "layernorm_final.weight", D),
            normB: Need(P + "layernorm_final.bias", D),
            heads: heads);
    }

    /// <summary>
    /// Logits for codebook <paramref name="codebookIdx"/> (1 to 7) at every frame of the window. <paramref name="codes"/> is
    /// [frames][8]; the input at each frame is the sum of codebooks 0 to <paramref name="codebookIdx"/>.
    /// </summary>
    public float[][] Logits(int[][] codes, int codebookIdx)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codebookIdx < CodebooksGiven || codebookIdx >= CodebooksTotal)
            throw new ArgumentOutOfRangeException(nameof(codebookIdx), codebookIdx, "Only codebooks 1 to 7 are predicted by the fine model.");
        int t = codes.Length;
        if (t == 0 || t > BarkArchitecture.BlockSize) throw new ArgumentException("Window must have 1 to 1024 frames.", nameof(codes));
        const int D = BarkArchitecture.Hidden;

        var x = new float[t * D];
        for (int f = 0; f < t; f++)
        {
            if (codes[f].Length != CodebooksTotal) throw new ArgumentException("Each frame needs 8 codes.", nameof(codes));
            for (int c = 0; c <= codebookIdx; c++)
            {
                int tok = codes[f][c];
                if (tok < 0 || tok >= Vocab) throw new ArgumentOutOfRangeException(nameof(codes), tok, "Code outside the fine vocabulary.");
                for (int i = 0; i < D; i++) x[f * D + i] += _embeds[c][tok * D + i];
            }
            for (int i = 0; i < D; i++) x[f * D + i] += _position[f * D + i];
        }

        for (int l = 0; l < _blocks.Length; l++)
        {
            Block b = _blocks[l];
            var h = new float[t * D];
            for (int f = 0; f < t; f++)
                Array.Copy(LayerNormBiased(x.AsSpan(f * D, D), b.Norm1W, b.Norm1B), 0, h, f * D, D);
            var qkv = new float[t * 3 * D];
            DenseKernels.LinearBatchedNoBias(h, b.AttProj, qkv, t, D, 3 * D);
            var att = FullAttention(qkv, t);
            var proj = new float[t * D];
            DenseKernels.LinearBatchedNoBias(att, b.OutProj, proj, t, D, D);
            for (int i = 0; i < x.Length; i++) x[i] += proj[i];

            var h2 = new float[t * D];
            for (int f = 0; f < t; f++)
                Array.Copy(LayerNormBiased(x.AsSpan(f * D, D), b.Norm2W, b.Norm2B), 0, h2, f * D, D);
            var mlp = new float[t * BarkArchitecture.MlpHidden];
            DenseKernels.LinearBatchedNoBias(h2, b.MlpIn, mlp, t, D, BarkArchitecture.MlpHidden);
            MimiCodecDecoder.GeluErfInPlace(mlp);
            var mlpOut = new float[t * D];
            DenseKernels.LinearBatchedNoBias(mlp, b.MlpOut, mlpOut, t, BarkArchitecture.MlpHidden, D);
            for (int i = 0; i < x.Length; i++) x[i] += mlpOut[i];
        }

        var final = new float[t * D];
        for (int f = 0; f < t; f++)
            Array.Copy(LayerNormBiased(x.AsSpan(f * D, D), _finalNormWeight, _finalNormBias), 0, final, f * D, D);
        var head = _heads[codebookIdx - CodebooksGiven];
        var logits = new float[t * Vocab];
        DenseKernels.LinearBatchedNoBias(final, head, logits, t, D, Vocab);
        var rows = new float[t][];
        for (int f = 0; f < t; f++) rows[f] = logits.AsSpan(f * Vocab, Vocab).ToArray();
        return rows;
    }

    private static float[] LayerNormBiased(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias)
    {
        var y = new float[x.Length];
        double mean = 0;
        for (int i = 0; i < x.Length; i++) mean += x[i];
        mean /= x.Length;
        double variance = 0;
        for (int i = 0; i < x.Length; i++) { double d = x[i] - mean; variance += d * d; }
        variance /= x.Length;
        float inv = (float)(1.0 / Math.Sqrt(variance + BarkArchitecture.LayerNormEps));
        for (int i = 0; i < x.Length; i++) y[i] = (float)(x[i] - mean) * inv * weight[i] + bias[i];
        return y;
    }

    /// <summary>Non-causal multi-head attention over all <paramref name="t"/> frames of a [t, 3*768] QKV buffer.</summary>
    private static float[] FullAttention(float[] qkv, int t)
    {
        const int D = BarkArchitecture.Hidden;
        const int H = BarkArchitecture.HeadDim;
        const int Stride = 3 * D;
        var outBuf = new float[t * D];
        float scale = 1f / MathF.Sqrt(H);
        var scores = new float[t];
        for (int head = 0; head < BarkArchitecture.Heads; head++)
        {
            int ho = head * H;
            for (int i = 0; i < t; i++)
            {
                float max = float.NegativeInfinity;
                for (int j = 0; j < t; j++)
                {
                    float s = 0f;
                    for (int d = 0; d < H; d++) s += qkv[i * Stride + ho + d] * qkv[j * Stride + D + ho + d];
                    scores[j] = s * scale;
                    if (scores[j] > max) max = scores[j];
                }
                float sum = 0f;
                for (int j = 0; j < t; j++) { scores[j] = MathF.Exp(scores[j] - max); sum += scores[j]; }
                for (int j = 0; j < t; j++)
                {
                    float p = scores[j] / sum;
                    for (int d = 0; d < H; d++) outBuf[i * D + ho + d] += p * qkv[j * Stride + 2 * D + ho + d];
                }
            }
        }
        return outBuf;
    }
}
