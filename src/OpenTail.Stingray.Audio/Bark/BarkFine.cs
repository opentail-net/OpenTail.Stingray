using System.Numerics.Tensors;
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
    private readonly Gpt2Network _layers;
    private readonly float[] _finalNormWeight;
    private readonly float[] _finalNormBias;
    private readonly float[][] _heads;    // [7][1056 * 768]

    private BarkFineModel(float[][] embeds, float[] position, Gpt2Network layers, float[] normW, float[] normB, float[][] heads)
    {
        _embeds = embeds;
        _position = position;
        _layers = layers;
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
        var weights = new BarkWeights(read, contains, "fine_acoustics.");
        return new BarkFineModel(
            embeds: [.. Enumerable.Range(0, CodebooksTotal).Select(c => weights.Read($"input_embeds_layers.{c}.weight", Vocab * D))],
            position: weights.Read("position_embeds_layer.weight", BarkArchitecture.BlockSize * D),
            layers: weights.Layers(DensePrecision.Float32, normBias: true),
            normW: weights.Read("layernorm_final.weight", D),
            normB: weights.Read("layernorm_final.bias", D),
            heads: [.. Enumerable.Range(0, CodebooksTotal - CodebooksGiven).Select(h => weights.Read($"lm_heads.{h}.weight", Vocab * D))]);
    }

    /// <summary>
    /// Logits for codebook <paramref name="codebookIdx"/> (1 to 7) at the frames of the window from <paramref name="from"/> on. <paramref name="codes"/> is
    /// [frames][8]; the input at each frame is the sum of codebooks 0 to <paramref name="codebookIdx"/>.
    /// </summary>
    public float[][] Logits(int[][] codes, int codebookIdx, int from = 0)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codebookIdx < CodebooksGiven || codebookIdx >= CodebooksTotal)
            throw new ArgumentOutOfRangeException(nameof(codebookIdx), codebookIdx, "Only codebooks 1 to 7 are predicted by the fine model.");
        int t = codes.Length;
        ArgumentOutOfRangeException.ThrowIfNegative(from);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(from, t);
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
                TensorPrimitives.Add(x.AsSpan(f * D, D), _embeds[c].AsSpan(tok * D, D), x.AsSpan(f * D, D));
            }
            TensorPrimitives.Add(x.AsSpan(f * D, D), _position.AsSpan(f * D, D), x.AsSpan(f * D, D));
        }

        x = _layers.Run(x, t, from, causal: false);
        int n = t - from;
        var final = new float[n * D];
        Gpt2Network.NormRows(x, n, _finalNormWeight, _finalNormBias, final);
        var logits = new float[n * Vocab];
        DenseKernels.LinearBatchedNoBias(final, _heads[codebookIdx - CodebooksGiven], logits, n, D, Vocab);
        return [.. logits.Chunk(Vocab)];
    }
}
