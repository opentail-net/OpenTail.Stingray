namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>One HuBERT-base block: self-attention and a feed-forward step, each followed by its residual and a LayerNorm.</summary>
public interface IHubertLayerWeights
{
    float[] AttnQWeight { get; }
    float[] AttnQBias { get; }
    float[] AttnKWeight { get; }
    float[] AttnKBias { get; }
    float[] AttnVWeight { get; }
    float[] AttnVBias { get; }
    float[] AttnOutWeight { get; }
    float[] AttnOutBias { get; }
    float[] SelfAttnLayerNormWeight { get; }
    float[] SelfAttnLayerNormBias { get; }
    float[] Fc1Weight { get; }
    float[] Fc1Bias { get; }
    float[] Fc2Weight { get; }
    float[] Fc2Bias { get; }
    float[] FinalLayerNormWeight { get; }
    float[] FinalLayerNormBias { get; }
}

/// <summary>
/// The HuBERT-base transformer that RVC and OmniVoice (with Higgs) both use, whole recordings at a time. The reference pads an odd number of
/// frames with one that no other frame may attend to, and cuts it off at the end; it changes nothing, so it is left out here.
/// </summary>
public static class HubertKernels
{
    /// <summary>Runs all layers over <paramref name="x"/>, [t][dim]. <paramref name="eachLayer"/> sees every layer's output, [t, dim].</summary>
    public static float[][] Transformer(float[][] x, IReadOnlyList<IHubertLayerWeights> layers, int dim, int heads, Action<float[]>? eachLayer = null)
    {
        int t = x.Length;
        var hidden = new float[t * dim];
        for (int i = 0; i < t; i++) x[i].AsSpan(0, dim).CopyTo(hidden.AsSpan(i * dim));
        var mixed = new float[t * dim];
        foreach (var l in layers)
        {
            float[] q = Linear(hidden, l.AttnQWeight, l.AttnQBias, dim), k = Linear(hidden, l.AttnKWeight, l.AttnKBias, dim),
                v = Linear(hidden, l.AttnVWeight, l.AttnVBias, dim);
            PackedAttention.Run(q, k, v, mixed, t, t, heads, dim / heads);
            AddAndNormalise(Linear(mixed, l.AttnOutWeight, l.AttnOutBias, dim), l.SelfAttnLayerNormWeight, l.SelfAttnLayerNormBias);

            int wide = l.Fc1Bias.Length;
            var h = Linear(hidden, l.Fc1Weight, l.Fc1Bias, dim);
            Parallel.For(0, t, i => ErfGelu.InPlace(h.AsSpan(i * wide, wide)));
            AddAndNormalise(Linear(h, l.Fc2Weight, l.Fc2Bias, wide), l.FinalLayerNormWeight, l.FinalLayerNormBias);
            eachLayer?.Invoke(hidden);
        }
        var output = new float[t][];
        for (int i = 0; i < t; i++) output[i] = hidden.AsSpan(i * dim, dim).ToArray();
        return output;

        float[] Linear(float[] input, float[] weight, float[] bias, int inDim)
        {
            int outDim = bias.Length;
            var y = new float[t * outDim];
            DenseKernels.LinearBatchedNoBias(input, weight, y, t, inDim, outDim);
            for (int i = 0; i < t; i++) TensorPrimitives.Add(y.AsSpan(i * outDim, outDim), bias, y.AsSpan(i * outDim, outDim));
            return y;
        }

        void AddAndNormalise(float[] change, float[] weight, float[] bias) => Parallel.For(0, t, i =>
        {
            var row = hidden.AsSpan(i * dim, dim);
            TensorPrimitives.Add(row, change.AsSpan(i * dim, dim), row);
            DenseKernels.LayerNorm(row.ToArray(), weight, bias).CopyTo(row);
        });
    }
}
