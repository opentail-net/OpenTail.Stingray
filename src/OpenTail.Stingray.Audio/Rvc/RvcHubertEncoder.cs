
namespace OpenTail.Stingray.Audio.Rvc;

/// <summary>
/// Real HuBERT-base (Wav2Vec2-family) content encoder forward pass for RVC, transcribed directly
/// from `examples/audio.cpp/src/framework/modules/speech_encoders/hubert_encoder.cpp`'s real
/// `build_hubert_graph` (not guessed): 7-stage valid (no-padding) conv1d feature extractor with
/// GroupNorm only after layer 0 (`FirstLayerGroupNorm`) and exact-erf GELU after every layer ->
/// LayerNorm + Linear feature projection (512-&gt;768) -> real weight-normalized grouped
/// positional conv (16 groups, kernel 128, added as a residual, NOT gated) -> encoder input
/// LayerNorm -> 12 standard post-LayerNorm (`attn -&gt; +residual -&gt; self_attn_layer_norm -&gt;
/// ffn -&gt; +residual -&gt; final_layer_norm`) transformer blocks, non-causal (bidirectional)
/// self-attention.
/// </summary>
public static class RvcHubertEncoder
{
    /// <summary>
    /// Runs the encoder on a 16kHz mono waveform. Returns frame-major [numFrames, 768] hidden
    /// states after all 12 layers (the real reference's `output_hidden_layer = 12` case, i.e.
    /// `v1_features=false` -- RVC v2's content features).
    /// </summary>
    public static float[][] Forward(RvcHubertWeights w, ReadOnlySpan<float> waveform16k)
    {
        // 1. Feature extractor: 7 valid (no-padding) conv1d layers, GroupNorm only after layer 0,
        // exact-erf GELU after every layer.
        //    Convs run as im2col + packed GEMM (shared Wav2Vec2FrontendKernels, 2026-09-25; they were scalar loops).
        float[] flat = waveform16k.ToArray();
        int frames = flat.Length, channels = 1;
        for (int layerIdx = 0; layerIdx < 7; layerIdx++)
        {
            flat = Primitives.Wav2Vec2FrontendKernels.Conv1dValid(flat, frames, channels, RvcHubertWeights.ConvKernel[layerIdx],
                RvcHubertWeights.ConvStride[layerIdx], w.PackedConv[layerIdx], out frames);
            channels = RvcHubertWeights.ConvDim[layerIdx];
            if (layerIdx == 0)
                Primitives.Wav2Vec2FrontendKernels.GroupNormPerChannel(flat, frames, channels, w.ConvLayer0GroupNormWeight, w.ConvLayer0GroupNormBias);
            Parallel.For(0, frames, i => ErfGelu.InPlace(flat.AsSpan(i * channels, channels)));
        }
        float[][] x = new float[frames][];
        for (int i = 0; i < frames; i++) x[i] = flat.AsSpan(i * channels, channels).ToArray();

        // 2. Feature projection: LayerNorm(512) + Linear(512->768).
        int t = x.Length;
        Parallel.For(0, t, i => x[i] = DenseKernels.LayerNorm(x[i], w.LayerNormWeight, w.LayerNormBias));
        var hidden = DenseKernels.LinearBatchedRows(x, w.PostExtractProjWeight, w.PostExtractProjBias, inDim: 512, outDim: RvcHubertWeights.HiddenDim);

        // 3. Positional conv: grouped conv1d (16 groups, kernel 128, pad=64 each side, output
        // trimmed by 1 trailing frame since kernel is even), exact-erf GELU, added as a residual.
        int hd = RvcHubertWeights.HiddenDim;
        var hiddenFlat = new float[t * hd];
        for (int i = 0; i < t; i++) hidden[i].CopyTo(hiddenFlat, i * hd);
        var posFlat = Primitives.Wav2Vec2FrontendKernels.GroupedConvSamePad(hiddenFlat, t, hd, w.PackedPosConv, w.PosConvBias, RvcHubertWeights.ConvPosKernel);
        var pos = new float[t][];
        for (int i = 0; i < t; i++) pos[i] = posFlat.AsSpan(i * hd, hd).ToArray();
        GeluErfInPlaceRows(pos);
        for (int i = 0; i < t; i++)
            for (int d = 0; d < RvcHubertWeights.HiddenDim; d++)
                hidden[i][d] += pos[i][d];

        // 4. Encoder input LayerNorm.
        Parallel.For(0, t, i => hidden[i] = DenseKernels.LayerNorm(hidden[i], w.EncoderLayerNormWeight, w.EncoderLayerNormBias));

        // 5. 12 standard post-LayerNorm transformer blocks, non-causal self-attention.
        return HubertKernels.Transformer(hidden, w.Layers, RvcHubertWeights.HiddenDim, RvcHubertWeights.NumHeads);
    }


    private static void GeluErfInPlaceRows(float[][] x) => Parallel.For(0, x.Length, i => ErfGelu.InPlace(x[i]));
}
