using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Xtts;

/// <summary>
/// Real XTTS-v2 conditioning path: mel-spectrogram (reference audio) -&gt;
/// `ConditioningEncoder` (conv1x1 init + 6x self-attention `AttentionBlock`) -&gt;
/// `PerceiverResampler` (32 learned latents cross-attending to the encoder output) -&gt; a
/// `[32, 1024]` conditioning sequence prefixed onto the GPT2's real input. See
/// <see cref="XttsConditioningWeights"/>'s doc comment for the real source this was confirmed
/// against.
/// </summary>
public static class XttsConditioningEncoder
{
    /// <summary>mel is channel-first [80, T] (reference audio's mel-spectrogram). Returns the real Perceiver-resampled conditioning latents, channel-first [1024, 32].</summary>
    public static float[] Encode(XttsConditioningWeights w, float[] mel, int t)
    {
        var h = VitsAttentionKernels.Conv1x1(mel, XttsConditioningWeights.MelDim, t, w.EncoderInitWeight, w.EncoderInitBias, XttsConditioningWeights.ModelDim);
        foreach (var block in w.EncoderBlocks)
            h = AttentionBlockForward(h, t, block);

        // h is channel-first [1024, T] -- PerceiverResampler's real input convention is [B, T, dim]
        // (token-major); transpose once here to token-major [T, 1024] for the perceiver's own math
        // (cross-attention is naturally expressed per-token), then transpose the final [32,1024]
        // output BACK to channel-first [1024, 32] to match this codebase's usual convention
        // (matches the real reference's own `conds.permute(0, 2, 1)).transpose(1, 2)` round trip).
        float[] hTokenMajor = VitsAttentionKernels.Transpose(h, XttsConditioningWeights.ModelDim, t);

        var latents = PerceiverResamplerForward(w, hTokenMajor, t);

        int numLatents = XttsConditioningWeights.PerceiverNumLatents;
        return VitsAttentionKernels.Transpose(latents, numLatents, XttsConditioningWeights.ModelDim);
    }

    /// <summary>Real `AttentionBlock`: GroupNorm(32) -> qkv conv1x1 -> self-attn (16 heads, no mask) -> proj_out conv1x1, residual added to the NORMALIZED input (`tortoise_norm=False`).</summary>
    private static float[] AttentionBlockForward(float[] x, int t, XttsAttentionBlockWeights bw)
    {
        int ch = XttsConditioningWeights.ModelDim;
        var xNorm = GroupNorm32(x, ch, t, bw.NormWeight, bw.NormBias);

        float[] qkv = VitsAttentionKernels.LinearRows(VitsAttentionKernels.Transpose(xNorm, ch, t), ch, t, bw.QkvWeight, bw.QkvBias, 3 * ch);
        float[] attended = QkvSelfAttention(qkv, t, ch, XttsConditioningWeights.EncoderHeads);
        float[] projOut = VitsAttentionKernels.Transpose(VitsAttentionKernels.LinearRows(attended, ch, t, bw.ProjOutWeight, bw.ProjOutBias, ch), t, ch);

        var output = new float[ch * t];
        TensorPrimitives.Add(xNorm, projOut, output);
        return output;
    }

    /// <summary>
    /// Self-attention over all rows. In <paramref name="qkv"/>, [t, 3 * ch], each head has its own query, key and value side by side (`qkv.reshape(bs * heads, ch * 3, length)`), not all
    /// queries first. The reference multiplies query and key by 1 / sqrt(sqrt(headDim)) each, which is the usual scale.
    /// </summary>
    private static float[] QkvSelfAttention(float[] qkv, int t, int ch, int heads)
    {
        int headDim = ch / heads;
        float[] sorted = new float[qkv.Length], output = new float[t * ch];
        for (int i = 0; i < t * 3 * ch; i += headDim)
        {
            int row = i / (3 * ch), block = i % (3 * ch) / headDim, head = block / 3, part = block % 3;
            qkv.AsSpan(i, headDim).CopyTo(sorted.AsSpan(row * 3 * ch + part * ch + head * headDim));
        }
        PackedAttention.Run(sorted, sorted.AsSpan(ch), sorted.AsSpan(2 * ch), output, t, t, heads, headDim, stride: 3 * ch);
        return output;
    }

    /// <summary>Real GroupNorm(32 groups, channel-first [C,T]): normalize each group (C/32 consecutive channels) jointly across (channels-in-group x T), then per-channel affine.</summary>
    private static float[] GroupNorm32(float[] x, int ch, int t, float[] gamma, float[] beta, float eps = 1e-5f)
    {
        const int groups = 32;
        int chPerGroup = ch / groups;
        var output = new float[ch * t];

        for (int g = 0; g < groups; g++)
        {
            int chStart = g * chPerGroup;
            double mean = 0, sumSq = 0;
            int n = chPerGroup * t;
            for (int c = chStart; c < chStart + chPerGroup; c++)
                for (int ti = 0; ti < t; ti++)
                    mean += x[c * t + ti];
            mean /= n;
            for (int c = chStart; c < chStart + chPerGroup; c++)
                for (int ti = 0; ti < t; ti++)
                {
                    double d = x[c * t + ti] - mean;
                    sumSq += d * d;
                }
            float invStd = (float)(1.0 / Math.Sqrt(sumSq / n + eps));
            for (int c = chStart; c < chStart + chPerGroup; c++)
            {
                float g0 = gamma[c], b0 = beta[c];
                for (int ti = 0; ti < t; ti++)
                    output[c * t + ti] = (float)((x[c * t + ti] - mean) * invStd) * g0 + b0;
            }
        }
        return output;
    }

    /// <summary>Real `PerceiverResampler.forward`: latents (broadcast to batch) cross-attend to [latents ++ context] for `depth` layers (each: cross-attn+residual, GEGLU FFN+residual), final RMSNorm. `x`/context here is token-major [T, ModelDim] (real reference's own convention for this stage).</summary>
    private static float[] PerceiverResamplerForward(XttsConditioningWeights w, float[] context, int contextT)
    {
        int dim = XttsConditioningWeights.ModelDim;
        int numLatents = XttsConditioningWeights.PerceiverNumLatents;
        var latents = (float[])w.PerceiverLatents.Clone(); // [numLatents, dim] token-major

        foreach (var layer in w.PerceiverLayers)
        {
            var attnOut = CrossAttention(latents, numLatents, context, contextT, dim, layer);
            for (int i = 0; i < latents.Length; i++) latents[i] += attnOut[i];

            var ffnOut = Geglu(latents, numLatents, layer);
            for (int i = 0; i < latents.Length; i++) latents[i] += ffnOut[i];
        }

        return RmsNormTokenMajor(latents, numLatents, dim, w.PerceiverNormGamma);
    }

    /// <summary>Real `Attention.forward` with `cross_attn_include_queries=True`: context for K/V is [latents ++ input] (concatenated along sequence), Q comes from latents only. No bias on any of to_q/to_kv/to_out. Token-major [T,dim] in/out.</summary>
    private static float[] CrossAttention(float[] latents, int numLatents, float[] context, int contextT, int dim, XttsPerceiverLayerWeights lw)
    {
        int heads = XttsConditioningWeights.PerceiverHeads;
        int headDim = XttsConditioningWeights.PerceiverDimHead;
        int dimInner = heads * headDim; // 512
        int kvLen = numLatents + contextT;
        var kvInput = new float[kvLen * dim];
        Array.Copy(latents, 0, kvInput, 0, latents.Length);
        Array.Copy(context, 0, kvInput, latents.Length, context.Length);

        var q = VitsAttentionKernels.LinearRows(latents, dim, numLatents, lw.ToQWeight, null, dimInner);
        var kv = VitsAttentionKernels.LinearRows(kvInput, dim, kvLen, lw.ToKvWeight, null, 2 * dimInner);

        float[] k = new float[kvLen * dimInner], v = new float[kvLen * dimInner], output = new float[numLatents * dimInner];
        for (int i = 0; i < kvLen; i++)
        {
            kv.AsSpan(i * 2 * dimInner, dimInner).CopyTo(k.AsSpan(i * dimInner));
            kv.AsSpan((i * 2 + 1) * dimInner, dimInner).CopyTo(v.AsSpan(i * dimInner));
        }
        PackedAttention.Run(q, k, v, output, numLatents, kvLen, heads, headDim);

        return VitsAttentionKernels.LinearRows(output, dimInner, numLatents, lw.ToOutWeight, null, dim);
    }

    /// <summary>Real GEGLU FeedForward: Linear(dim->2*inner) -> split -> x*GELU(gates) -> Linear(inner->dim). GELU here is the real erf-based GELU (PyTorch's `F.gelu` default, NOT the tanh approximation the GPT2 trunk's MLP uses).</summary>
    private static float[] Geglu(float[] x, int numTokens, XttsPerceiverLayerWeights lw)
    {
        int dim = XttsConditioningWeights.ModelDim;
        int inner = XttsConditioningWeights.PerceiverFfnInner;

        var h = VitsAttentionKernels.LinearRows(x, dim, numTokens, lw.Ffn0Weight, lw.Ffn0Bias, 2 * inner);
        var gated = new float[numTokens * inner];
        for (int ti = 0; ti < numTokens; ti++)
        {
            int rowBase = ti * 2 * inner;
            int outBase = ti * inner;
            for (int d = 0; d < inner; d++)
                gated[outBase + d] = h[rowBase + d] * Cpu.ErfGelu.Apply(h[rowBase + inner + d]);
        }
        return VitsAttentionKernels.LinearRows(gated, inner, numTokens, lw.Ffn2Weight, lw.Ffn2Bias, dim);
    }

    private static float[] RmsNormTokenMajor(float[] x, int numTokens, int dim, float[] gamma)
    {
        float scale = MathF.Sqrt(dim);
        var output = new float[x.Length];
        for (int ti = 0; ti < numTokens; ti++)
        {
            int baseIdx = ti * dim;
            double sumSq = 0;
            for (int d = 0; d < dim; d++) sumSq += (double)x[baseIdx + d] * x[baseIdx + d];
            float invNorm = (float)(1.0 / Math.Max(Math.Sqrt(sumSq), 1e-12));
            for (int d = 0; d < dim; d++)
                output[baseIdx + d] = x[baseIdx + d] * invNorm * scale * gamma[d];
        }
        return output;
    }
}
