
namespace OpenTail.Stingray.Audio.OmniVoice;

/// <summary>
/// Real HuBERT-base (Wav2Vec2-family) semantic encoder forward pass for OmniVoice, the same network as <see cref="Rvc.RvcHubertEncoder"/>
/// with weights from another source; the transformer is shared (<see cref="HubertKernels"/>).
/// </summary>
public static class OmniVoiceSemanticEncoder
{
    /// <summary>Runs the encoder on a 16kHz mono waveform. Returns frame-major [numFrames, 768]
    /// hidden states after all 12 layers.</summary>
    public static float[][] Forward(OmniVoiceSemanticWeights w, ReadOnlySpan<float> waveform16k) =>
        HubertKernels.Transformer(Embed(w, waveform16k), w.Layers, OmniVoiceSemanticWeights.HiddenDim, OmniVoiceSemanticWeights.NumHeads);

    /// <summary>The convolutions, the projection and the positional convolution: what the first layer reads.</summary>
    private static float[][] Embed(OmniVoiceSemanticWeights w, ReadOnlySpan<float> waveform16k)
    {
        float[][] x = ToFrames1Channel(waveform16k);
        int channels = 1;
        for (int layerIdx = 0; layerIdx < 7; layerIdx++)
        {
            x = Conv1dValid(x, channels, w.ConvWeights[layerIdx], outCh: OmniVoiceSemanticWeights.ConvDim[layerIdx], kernel: OmniVoiceSemanticWeights.ConvKernel[layerIdx], stride: OmniVoiceSemanticWeights.ConvStride[layerIdx]);
            channels = OmniVoiceSemanticWeights.ConvDim[layerIdx];
            if (layerIdx == 0)
                x = GroupNorm(x, w.ConvLayer0GroupNormWeight, w.ConvLayer0GroupNormBias);
            GeluErfInPlaceRows(x);
        }

        int t = x.Length;
        Parallel.For(0, t, i => x[i] = DenseKernels.LayerNorm(x[i], w.FeatureProjLayerNormWeight, w.FeatureProjLayerNormBias));
        var hidden = DenseKernels.LinearBatchedRows(x, w.FeatureProjWeight, w.FeatureProjBias, inDim: 512, outDim: OmniVoiceSemanticWeights.HiddenDim);

        var pos = GroupedConv1dSamePad(hidden, OmniVoiceSemanticWeights.HiddenDim, w.PosConvWeight, w.PosConvBias,
            groups: OmniVoiceSemanticWeights.ConvPosGroups, kernel: OmniVoiceSemanticWeights.ConvPosKernel);
        GeluErfInPlaceRows(pos);
        for (int i = 0; i < t; i++)
            for (int d = 0; d < OmniVoiceSemanticWeights.HiddenDim; d++)
                hidden[i][d] += pos[i][d];

        Parallel.For(0, t, i => hidden[i] = DenseKernels.LayerNorm(hidden[i], w.EncoderLayerNormWeight, w.EncoderLayerNormBias));
        return hidden;
    }

    /// <summary>
    /// Real hidden-state-averaged variant, ported from Higgs Audio TTS's `codec.cpp`
    /// (`hubert_hidden_state_mean`/`downsample_time_by_2`) and confirmed to match OmniVoice's own
    /// real `build_hubert_sequence_mean` formula exactly (same running-sum-of-all-13-snapshots
    /// average, `audio_tokenizer.cpp` line ~1580 -- not guessed), added 2026-09-07: instead of
    /// returning the FINAL layer's hidden states (what <see cref="Forward"/> does, correct for
    /// OmniVoice's own DEFAULT usage elsewhere), this AVERAGES the hidden state across all 13 real
    /// snapshots (the post-pos-conv/layer-norm state PLUS each of the 12 layers' own output,
    /// divided by 13), then keeps every `downsampleStride`-th frame up to `targetFrames` (real
    /// even-index selection, NOT pair-averaging).
    ///
    /// <para><b>Real, confirmed stride mechanism difference</b> (not assumed identical): Higgs's
    /// real reference hardcodes stride 2 (`downsample_time_by_2`); OmniVoice's own real reference
    /// computes a GENERAL stride from its own config (`semantic_downsample_factor` =
    /// `hop_length / (sample_rate/semantic_sample_rate) / downsample_factor`, real formula, not
    /// necessarily 2) and additionally uses a real `EmbeddingModule`-based INDEX GATHER
    /// (`downsample[i] = i * factor`) rather than a plain slice -- mathematically identical to a
    /// stride-`factor` even-index selection for a monotonic increasing index array (which is what
    /// OmniVoice's real code always writes), so this single parameterized method correctly serves
    /// both real reference call sites.</para>
    /// </summary>
    public static float[][] ForwardHiddenStateMean(OmniVoiceSemanticWeights w, ReadOnlySpan<float> waveform16k, int targetFrames, int downsampleStride = 2)
    {
        int dim = OmniVoiceSemanticWeights.HiddenDim;
        // Real running sum, starting from the post-pos-conv/layer-norm state (BEFORE layer 0).
        var embedded = Embed(w, waveform16k);
        var sum = new float[embedded.Length * dim];
        for (int i = 0; i < embedded.Length; i++) embedded[i].CopyTo(sum, i * dim);
        HubertKernels.Transformer(embedded, w.Layers, dim, OmniVoiceSemanticWeights.NumHeads, hidden => TensorPrimitives.Add(sum, hidden, sum));
        TensorPrimitives.Multiply(sum, 1f / (OmniVoiceSemanticWeights.NumLayers + 1), sum);

        // Real `downsample_time_by_2`: keep only even-indexed frames, up to targetFrames -- NOT
        // pair-averaging.
        var output = new float[targetFrames][];
        for (int f = 0; f < targetFrames; f++)
            output[f] = sum.AsSpan(f * downsampleStride * dim, dim).ToArray();
        return output;
    }

    private static float[][] ToFrames1Channel(ReadOnlySpan<float> waveform)
    {
        var frames = new float[waveform.Length][];
        for (int i = 0; i < waveform.Length; i++) frames[i] = [waveform[i]];
        return frames;
    }

    private static float[][] Conv1dValid(float[][] input, int cin, float[] weight, int outCh, int kernel, int stride)
    {
        int tIn = input.Length;
        int tOut = (tIn - kernel) / stride + 1;
        var output = new float[tOut][];

        // A block of output times at once as a matrix product: a patch row is [ic][k], the order of the weight's [outCh, inCh, kernel].
        int cols = cin * kernel;
        int block = Math.Clamp((1 << 19) / cols, 1, Math.Max(1, tOut));
        var patches = new float[block * cols];
        var y = new float[block * outCh];
        for (int first = 0; first < tOut; first += block)
        {
            int count = Math.Min(block, tOut - first);
            System.Threading.Tasks.Parallel.For(0, count, r =>
            {
                int srcBase = (first + r) * stride;
                for (int k = 0; k < kernel; k++)
                {
                    var src = input[srcBase + k];
                    for (int ic = 0; ic < cin; ic++) patches[r * cols + ic * kernel + k] = src[ic];
                }
            });
            OpenTail.Stingray.Audio.Primitives.DenseKernels.LinearBatchedNoBias(patches, weight, y, count, cols, outCh);
            for (int r = 0; r < count; r++) output[first + r] = y.AsSpan(r * outCh, outCh).ToArray();
        }
        return output;
    }

    private static float[][] GroupNorm(float[][] x, float[] weight, float[] bias, float eps = 1e-5f)
    {
        int t = x.Length;
        int channels = weight.Length;
        var output = new float[t][];
        for (int i = 0; i < t; i++) output[i] = new float[channels];
        System.Threading.Tasks.Parallel.For(0, channels, c =>
        {
            double sum = 0, sumSq = 0;
            for (int i = 0; i < t; i++) { double v = x[i][c]; sum += v; sumSq += v * v; }
            double mean = sum / t;
            double variance = Math.Max(0, sumSq / t - mean * mean);
            double invStd = 1.0 / Math.Sqrt(variance + eps);
            for (int i = 0; i < t; i++)
                output[i][c] = (float)(((x[i][c] - mean) * invStd) * weight[c] + bias[c]);
        });
        return output;
    }

    private static void GeluErfInPlaceRows(float[][] x) => Parallel.For(0, x.Length, i => ErfGelu.InPlace(x[i]));

    private static float[][] GroupedConv1dSamePad(float[][] input, int channels, float[] weight, float[] bias, int groups, int kernel)
    {
        int t = input.Length;
        int pad = kernel / 2;
        int chPerGroup = channels / groups;
        int tConv = t + 1;
        var conv = new float[tConv][];
        System.Threading.Tasks.Parallel.For(0, tConv, to =>
        {
            var row = new float[channels];
            int cols = chPerGroup * kernel;
            var patch = new float[cols];
            for (int g = 0; g < groups; g++)
            {
                int chBase = g * chPerGroup;
                // The group's inputs under the kernel once, [ic][k] as the weight rows are; zeros beyond both ends.
                Array.Clear(patch);
                for (int k = Math.Max(0, pad - to); k < Math.Min(kernel, t + pad - to); k++)
                {
                    var src = input[to - pad + k];
                    for (int icLocal = 0; icLocal < chPerGroup; icLocal++) patch[icLocal * kernel + k] = src[chBase + icLocal];
                }
                for (int oc = chBase; oc < chBase + chPerGroup; oc++)
                    row[oc] = bias[oc] + TensorPrimitives.Dot(weight.AsSpan(oc * cols, cols), patch);
            }
            conv[to] = row;
        });
        var output = new float[t][];
        Array.Copy(conv, output, t);
        return output;
    }
}
