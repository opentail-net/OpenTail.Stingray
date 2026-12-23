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

        var x = CodecTransformerKernels.Linear(latent, w.InputProjWeight, t, w.LatentDim, dim);
        AddRows(x, w.InputProjBias, t);
        var rope = new CodecTransformerKernels.Rope(t, w.HeadDim, w.RopeTheta, interleaved: false);
        foreach (var l in w.Layers)
            CodecTransformerKernels.Layer(x, t, new(l.AttnNormWeight, l.QWeight, l.KWeight, l.VWeight, l.OWeight, l.AttnScale, l.FfnNormWeight,
                l.GateWeight, l.UpWeight, l.DownWeight, l.FfnScale), w.NumHeads, w.HeadDim, w.SlidingWindow, w.RmsNormEps, rope);

        var normed = new float[t * dim];
        RowKernels.RmsNormRows(x, normed, t, dim, w.NormWeight, w.RmsNormEps);
        var y = CodecTransformerKernels.Linear(normed, w.OutputProjWeight, t, dim, w.LatentDim);
        AddRows(y, w.OutputProjBias, t);

        var output = new float[t][];
        for (int i = 0; i < t; i++) output[i] = y.AsSpan(i * w.LatentDim, w.LatentDim).ToArray();
        return output;
    }

    private static void AddRows(float[] x, float[] bias, int rows)
    {
        for (int i = 0; i < rows; i++)
        {
            var row = x.AsSpan(i * bias.Length, bias.Length);
            TensorPrimitives.Add(row, bias, row);
        }
    }
}
