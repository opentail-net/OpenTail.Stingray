using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Kokoro;

/// <summary>
/// PLBERT text encoder: HF ALBERT-style transformer (examples/kokoro-py/modules.py CustomAlbert,
/// wrapping transformers.AlbertModel). Parameter-shared: the SAME attn/ffn weight set is applied
/// <see cref="KokoroWeights.BertNumHiddenLayers"/> times in a loop (that's why the GGUF file has
/// only one un-indexed bert.attn_*/bert.ffn_* tensor set, not one per layer).
///
/// Verified against examples/kokoro-py/model.py's KModel.forward (the exact real algorithm --
/// see docs/audio-review-progress.md "Kokoro exact algorithm") and against HF transformers'
/// AlbertModel/AlbertLayer/AlbertAttention source (post-LN block: residual+LN after attention,
/// residual+LN after FFN; layer_norm_eps=1e-12, hidden_act="gelu_new" tanh-approximation --
/// ALBERT's own defaults, not Whisper/GPT2's). Assumes a single utterance with no padding
/// (text_mask all-false), matching how this pipeline is actually driven.
/// </summary>
public static class KokoroBertEncoder
{
    private const float LayerNormEps = 1e-12f;

    /// <summary>Positions the model has, the marks at both ends included.</summary>
    public const int MaxTokens = 512;

    /// <summary>Runs the full embeddings + 12x shared-layer ALBERT stack. Returns last_hidden_state, [T, 768] row-major.</summary>
    public static float[] Forward(KokoroWeights weights, ReadOnlySpan<int> inputIds)
    {
        var bert = weights.Bert;
        int t = inputIds.Length;
        int embSize = weights.BertEmbeddingSize;   // 128
        int hidden = weights.BertHiddenSize;        // 768
        int heads = weights.BertNumHeads;           // 12
        int headDim = hidden / heads;                // 64
        int ffDim = weights.BertIntermediateSize;    // 2048

        // 1. Embeddings: word + position + token_type(=0), then LayerNorm, in embSize (128) dims.
        var emb = new float[t * embSize];
        for (int i = 0; i < t; i++)
        {
            int tok = inputIds[i];
            var wSpan = bert.EmbdTokWeight.AsSpan(tok * embSize, embSize);
            var pSpan = bert.EmbdPosWeight.AsSpan(i * embSize, embSize);
            var tSpan = bert.EmbdTtWeight.AsSpan(0, embSize);
            var dst = emb.AsSpan(i * embSize, embSize);
            System.Numerics.Tensors.TensorPrimitives.Add(wSpan, pSpan, dst);
            System.Numerics.Tensors.TensorPrimitives.Add(dst, tSpan, dst);
        }
        var embNormed = new float[t * embSize];
        unsafe
        {
            fixed (float* src = emb, dst = embNormed, w = bert.EmbdLnWeight, b = bert.EmbdLnBias)
            {
                for (int i = 0; i < t; i++)
                    SimdKernels.LayerNorm(dst + i * embSize, src + i * embSize, w, b, embSize, LayerNormEps);
            }
        }

        // 2. Project embSize (128) -> hidden (768).
        var hiddenStates = new float[t * hidden];
        bert.EmbdProj.Forward(embNormed, hiddenStates, t);

        // 3. Shared transformer layer, applied BertNumHiddenLayers times.
        var q = new float[t * hidden];
        var k = new float[t * hidden];
        var v = new float[t * hidden];
        var attnCtx = new float[t * hidden];
        var attnProj = new float[t * hidden];
        var ffnMid = new float[t * ffDim];
        var ffnOut = new float[t * hidden];

        for (int layer = 0; layer < weights.BertNumHiddenLayers; layer++)
        {
            bert.AttnQ.Forward(hiddenStates, q, t);
            bert.AttnK.Forward(hiddenStates, k, t);
            bert.AttnV.Forward(hiddenStates, v, t);
            PackedAttention.Run(q, k, v, attnCtx, t, t, heads, headDim);

            bert.AttnO.Forward(attnCtx, attnProj, t);

            // residual + LN
            System.Numerics.Tensors.TensorPrimitives.Add(attnProj, hiddenStates, attnProj);
            unsafe
            {
                fixed (float* src = attnProj, dst = hiddenStates, w = bert.AttnLnWeight, b = bert.AttnLnBias)
                {
                    for (int i = 0; i < t; i++)
                        SimdKernels.LayerNorm(dst + i * hidden, src + i * hidden, w, b, hidden, LayerNormEps);
                }
            }

            // FFN: hidden -> ffDim -> hidden, GELU (tanh approximation, ALBERT's "gelu_new") in between.
            bert.FfnUp.Forward(hiddenStates, ffnMid, t);
            unsafe
            {
                fixed (float* mid = ffnMid) SimdKernels.GeluInPlace(mid, t * ffDim);
            }

            bert.FfnDown.Forward(ffnMid, ffnOut, t);

            // residual + LN
            System.Numerics.Tensors.TensorPrimitives.Add(ffnOut, hiddenStates, ffnOut);
            unsafe
            {
                fixed (float* src = ffnOut, dst = hiddenStates, w = bert.FfnLnWeight, b = bert.FfnLnBias)
                {
                    for (int i = 0; i < t; i++)
                        SimdKernels.LayerNorm(dst + i * hidden, src + i * hidden, w, b, hidden, LayerNormEps);
                }
            }
        }

        return hiddenStates;
    }

    /// <summary>Projects last_hidden_state [T,768] to [T,512] via bert_proj (KModel.bert_encoder), channel-first output [512,T].</summary>
    public static float[] ProjectToWorkingDim(KokoroWeights weights, float[] lastHiddenState, int t)
    {
        int hidden = weights.BertHiddenSize;
        int outDim = weights.HiddenDim; // 512
        var projected = new float[t * outDim];
        weights.BertProj.Forward(lastHiddenState, projected, t);

        // transpose [T, outDim] -> [outDim, T] (channel-first, matches d_en in model.py)
        var channelFirst = new float[outDim * t];
        for (int i = 0; i < t; i++)
            for (int d = 0; d < outDim; d++)
                channelFirst[d * t + i] = projected[i * outDim + d];
        return channelFirst;
    }
}
