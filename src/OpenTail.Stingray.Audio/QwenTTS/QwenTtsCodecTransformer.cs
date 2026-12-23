using System.Numerics.Tensors;
using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Cpu;


namespace OpenTail.Stingray.Audio.QwenTTS;

/// <summary>
/// Real batch (whole-utterance) forward pass for the Qwen3-TTS 12Hz codec decoder's own 8-layer
/// transformer, transcribed directly from the real, local
/// `examples/qwentts.cpp/src/tokenizer-transformer.h`'s `tok_trans_forward`/
/// `tok_trans_layer_forward` -- see <see cref="QwenTtsCodecTransformerWeights"/>'s doc comment
/// for the full architecture derivation.
///
/// <para>Real per-layer math: pre-RMSNorm -&gt; full MHA (NOT GQA, no QK-norm) with NEOX RoPE
/// (theta=10000) -&gt; causal SLIDING-WINDOW attention (window=72: query q attends to keys in
/// <c>[max(0,q-71), q]</c>, not the whole causal prefix) -&gt; o_proj -&gt; per-channel LayerScale
/// multiply -&gt; residual add -&gt; pre-RMSNorm -&gt; SwiGLU FFN -&gt; per-channel LayerScale
/// multiply -&gt; residual add. The whole utterance (all T frames) is processed in one batched
/// pass -- there is no autoregressive dependency here (unlike the Talker/Code Predictor), since
/// the codec DECODES a complete, already-known code sequence.</para>
/// </summary>
public static class QwenTtsCodecTransformer
{
    /// <summary>Real forward: latent[T][1024] (post RVQ decode + pre-conv) -&gt; latent[T][1024] (pre-ConvNeXt-upsample), via `input_proj` -&gt; 8 layers -&gt; final RMSNorm -&gt; `output_proj`.</summary>
    public static float[][] Forward(QwenTtsCodecTransformerWeights w, float[][] latentIn)
    {
        int t = latentIn.Length, dim = w.HiddenSize;
        var latent = new float[t * w.LatentDim];
        for (int i = 0; i < t; i++) latentIn[i].AsSpan(0, w.LatentDim).CopyTo(latent.AsSpan(i * w.LatentDim));

        var x = Linear(latent, w.InputProjWeight, t, w.LatentDim, dim);
        AddRows(x, w.InputProjBias, t);
        var (cos, sin) = RopeTable(t, w.HeadDim, w.RopeTheta);
        foreach (var layer in w.Layers) Layer(x, t, layer, w, cos, sin);

        var normed = new float[t * dim];
        RowKernels.RmsNormRows(x, normed, t, dim, w.NormWeight, w.RmsNormEps);
        var y = Linear(normed, w.OutputProjWeight, t, dim, w.LatentDim);
        AddRows(y, w.OutputProjBias, t);

        var output = new float[t][];
        for (int i = 0; i < t; i++) output[i] = y.AsSpan(i * w.LatentDim, w.LatentDim).ToArray();
        return output;
    }

    /// <summary>One layer over <paramref name="x"/> [t, hidden], in place.</summary>
    private static void Layer(float[] x, int t, QwenTtsCodecTransformerLayerWeights lw, QwenTtsCodecTransformerWeights w, float[] cos, float[] sin)
    {
        int dim = w.HiddenSize, heads = w.NumHeads, headDim = w.HeadDim, window = w.SlidingWindow;
        int qkvDim = heads * headDim; // full MHA: q/k/v all this width

        var normed = new float[t * dim];
        RowKernels.RmsNormRows(x, normed, t, dim, lw.AttnNormWeight, w.RmsNormEps);
        var q = Linear(normed, lw.QWeight, t, dim, qkvDim);
        var k = Linear(normed, lw.KWeight, t, dim, qkvDim);
        var v = Linear(normed, lw.VWeight, t, dim, qkvDim);
        ApplyRopeNeox(q, t, heads, headDim, cos, sin);
        ApplyRopeNeox(k, t, heads, headDim, cos, sin);

        var context = new float[t * qkvDim];
        PackedAttention.Run(q, k, v, context, t, t, heads, headDim, range: i => (Math.Max(0, i - window + 1), i + 1));
        AddScaledRows(x, Linear(context, lw.OWeight, t, qkvDim, dim), lw.AttnScale, t);

        RowKernels.RmsNormRows(x, normed, t, dim, lw.FfnNormWeight, w.RmsNormEps);
        var gate = Linear(normed, lw.GateWeight, t, dim, w.IntermediateSize);
        var up = Linear(normed, lw.UpWeight, t, dim, w.IntermediateSize);
        TensorPrimitives.Multiply(up, gate, up);
        TensorPrimitives.Sigmoid(gate, gate); // SiLU(gate) * up = sigmoid(gate) * gate * up
        TensorPrimitives.Multiply(up, gate, up);
        AddScaledRows(x, Linear(up, lw.DownWeight, t, w.IntermediateSize, dim), lw.FfnScale, t);
    }

    private static float[] Linear(float[] x, float[] weight, int rows, int inDim, int outDim)
    {
        var y = new float[rows * outDim];
        DenseKernels.LinearBatchedNoBias(x, weight, y, rows, inDim, outDim);
        return y;
    }

    private static void AddRows(float[] x, float[] bias, int rows)
    {
        for (int i = 0; i < rows; i++)
        {
            var row = x.AsSpan(i * bias.Length, bias.Length);
            TensorPrimitives.Add(row, bias, row);
        }
    }

    /// <summary>x += y * scale, with one scale per channel (LayerScale).</summary>
    private static void AddScaledRows(float[] x, float[] y, float[] scale, int rows)
    {
        for (int i = 0; i < rows; i++)
        {
            var row = x.AsSpan(i * scale.Length, scale.Length);
            TensorPrimitives.MultiplyAdd(y.AsSpan(i * scale.Length, scale.Length), scale, row, row);
        }
    }

    private static (float[] Cos, float[] Sin) RopeTable(int t, int headDim, float freqBase)
    {
        int half = headDim / 2;
        float[] cos = new float[t * half], sin = new float[t * half];
        for (int i = 0; i < half; i++)
        {
            float freq = 1f / MathF.Pow(freqBase, 2f * i / headDim);
            for (int p = 0; p < t; p++) (sin[p * half + i], cos[p * half + i]) = MathF.SinCos(p * freq);
        }
        return (cos, sin);
    }

    /// <summary>Real NEOX RoPE (half-split rotation), matching the real `ggml_rope_ext(..., GGML_ROPE_TYPE_NEOX, ...)` call.</summary>
    private static void ApplyRopeNeox(float[] x, int t, int heads, int headDim, float[] cos, float[] sin)
    {
        int half = headDim / 2;
        for (int p = 0; p < t; p++)
            for (int h = 0; h < heads; h++)
            {
                var head = x.AsSpan((p * heads + h) * headDim, headDim);
                for (int i = 0; i < half; i++)
                {
                    float a = head[i], b = head[i + half], c = cos[p * half + i], s = sin[p * half + i];
                    head[i] = a * c - b * s;
                    head[i + half] = a * s + b * c;
                }
            }
    }
}
