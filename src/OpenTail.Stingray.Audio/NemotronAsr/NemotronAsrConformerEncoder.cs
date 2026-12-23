
namespace OpenTail.Stingray.Audio.NemotronAsr;

/// <summary>
/// Nemotron 3.5 ASR's 24-layer FastConformer encoder stack (offline/full-utterance mode),
/// transcribed directly from `examples/audio.cpp/src/models/nemotron_asr/encoder.cpp`'s
/// `build_encoder_layer`/`NemotronEncoderRuntime::encode` (the real offline entry point, NOT the
/// streaming-chunk path) and `framework/modules/asr_helpers.cpp`'s
/// `fill_asr_chunked_attention_bias` (not guessed). Each block: macaron FFN1 (half-step residual,
/// SiLU) -&gt; Transformer-XL relative-position self-attention with untied u/v biases, under a
/// real CHUNKED attention mask (NOT plain causal): frames are grouped into chunks of size
/// `lookahead_tokens+1` (default lookahead=3 -&gt; chunk=4), and query chunk `qc` may attend to key
/// chunk `kc` iff `0 &lt;= qc-kc &lt;= floor((sliding_window-1)/chunk)` (`sliding_window=57` -&gt;
/// `left_chunks=14`) -&gt; depthwise-conv+GLU conv module (real LayerNorm, kernel=9, causal-padded)
/// -&gt; macaron FFN2 (half-step residual) -&gt; final LayerNorm. A per-frame one-hot `prompt` vector
/// (`num_prompts=128`, default `prompt_id=101` = the en-US language/task slot) is concatenated
/// after the Conformer stack and run through a 2-layer ReLU MLP (`prompt_kernel.0/2` in the real
/// checkpoint) before a final projection to `decoder_hidden_size` -- this last projection is
/// assumed (not yet independently confirmed) to be the SAME real tensor as `joint.enc` (the RNNT
/// joint network's own encoder-side projection, `Linear(1024-&gt;640)`), since no separate
/// `encoder_projector` tensor exists in this checkpoint and the dimensions match exactly; flag
/// this assumption if RNNT decode later doesn't golden-verify.
/// </summary>
public static class NemotronAsrConformerEncoder
{
    /// <summary>
    /// hiddenIn is per-frame [T][HiddenDim] from <see cref="NemotronAsrSubsampling"/>. Returns the
    /// final `decoder_hidden_size`-wide per-frame projection (matching `joint.enc`'s output dim)
    /// after the full Conformer stack + prompt conditioning.
    /// </summary>
    public static float[][] Forward(NemotronAsrWeights w, float[][] hiddenIn, int promptId = 101, int lookaheadTokens = 3)
    {
        int t = hiddenIn.Length;
        int hidden = w.HiddenDim;

        var posEmb = RelativePositionalEncoding(t, hidden);
        var keys = VisibleKeys(t, leftContext: SlidingWindow - 1, rightContext: lookaheadTokens);

        var x = hiddenIn;
        foreach (var layer in w.Layers)
            x = ConformerLayer(w, layer, x, posEmb, keys, t);

        // Prompt conditioning: concat one-hot(num_prompts) -> Linear(hidden+128->2048) -> ReLU -> Linear(2048->hidden)
        var promptOneHot = new float[128];
        promptOneHot[promptId] = 1f;
        var withPrompt = new float[t][];
        for (int i = 0; i < t; i++) withPrompt[i] = [.. x[i].AsSpan(0, hidden), .. promptOneHot];
        var h1 = DenseKernels.LinearBatchedRows(withPrompt, w.PromptKernel0Weight, w.PromptKernel0Bias, hidden + 128, w.PromptIntermediateSize);
        foreach (var row in h1) TensorPrimitives.Max(row, 0f, row);
        var afterPrompt = DenseKernels.LinearBatchedRows(h1, w.PromptKernel2Weight, w.PromptKernel2Bias, w.PromptIntermediateSize, hidden);

        // Final projection to decoder_hidden_size -- see class doc comment re: joint.enc assumption.
        return DenseKernels.LinearBatchedRows(afterPrompt, w.JointEncWeight, w.JointEncBias, hidden, w.JointDim);
    }

    private const int SlidingWindow = 57; // asr.encoder.sliding_window, real checkpoint metadata constant

    private static float[][] ConformerLayer(NemotronAsrWeights w, NemotronAsrConformerLayer l, float[][] x, float[][] posEmbProjectedInput, Func<int, (int From, int To)> keys, int t)
    {
        int hidden = w.HiddenDim;

        // FF1 (macaron, half-step)
        var ff1Norm = LayerNormRows(x, hidden, l.NormFf1Weight, l.NormFf1Bias);
        var ff1 = FeedForward(ff1Norm, l.Ff1Linear1Weight, l.Ff1Linear1Bias, l.Ff1Linear2Weight, l.Ff1Linear2Bias, hidden, w.FfDim);
        var afterFf1 = AddScaled(x, ff1, 0.5f);

        // Self-attention (Transformer-XL rel-pos, chunked mask)
        var attnNorm = LayerNormRows(afterFf1, hidden, l.NormAttnWeight, l.NormAttnBias);
        var attn = RelPosSelfAttention(w, l, attnNorm, posEmbProjectedInput, keys, t);
        var afterAttn = Add(afterFf1, attn);

        // Conv module
        var convNorm = LayerNormRows(afterAttn, hidden, l.NormConvWeight, l.NormConvBias);
        var conv = ConvModule(w, l, convNorm, t);
        var afterConv = Add(afterAttn, conv);

        // FF2 (macaron, half-step)
        var ff2Norm = LayerNormRows(afterConv, hidden, l.NormFf2Weight, l.NormFf2Bias);
        var ff2 = FeedForward(ff2Norm, l.Ff2Linear1Weight, l.Ff2Linear1Bias, l.Ff2Linear2Weight, l.Ff2Linear2Bias, hidden, w.FfDim);
        var afterFf2 = AddScaled(afterConv, ff2, 0.5f);

        return LayerNormRows(afterFf2, hidden, l.NormOutWeight, l.NormOutBias);
    }

    private static float[][] FeedForward(float[][] xRows, float[] w1, float[]? b1, float[] w2, float[]? b2, int hidden, int ffDim)
    {
        var h = DenseKernels.LinearBatchedRows(xRows, w1, b1, hidden, ffDim);
        Parallel.ForEach(h, SiluInPlace);
        return DenseKernels.LinearBatchedRows(h, w2, b2, ffDim, hidden);
    }

    private static float[][] RelPosSelfAttention(NemotronAsrWeights w, NemotronAsrConformerLayer l, float[][] xRows, float[][] posEmbRaw, Func<int, (int From, int To)> keys, int t)
    {
        int hidden = w.HiddenDim;
        int heads = w.NumHeads;
        int headDim = w.HeadDim;
        var q = DenseKernels.LinearBatchedRows(xRows, l.AttnQWeight, null, hidden, hidden);
        var k = DenseKernels.LinearBatchedRows(xRows, l.AttnKWeight, null, hidden, hidden);
        var v = DenseKernels.LinearBatchedRows(xRows, l.AttnVWeight, null, hidden, hidden);
        var positions = DenseKernels.LinearBatchedRows(posEmbRaw, l.AttnPosWeight, null, hidden, hidden);
        var context = ConformerKernels.RelPosAttention(q, k, v, positions, l.AttnPosBiasU, l.AttnPosBiasV, heads, headDim, keys);
        return DenseKernels.LinearBatchedRows(context, l.AttnOutWeight, null, hidden, hidden);
    }

    private static float[][] ConvModule(NemotronAsrWeights w, NemotronAsrConformerLayer l, float[][] xRows, int t)
    {
        int hidden = w.HiddenDim;
        var glu = ConformerKernels.Glu(DenseKernels.LinearBatchedRows(xRows, l.ConvPw1Weight, null, hidden, 2 * hidden));
        // Causal: all the padding is on the left.
        var conv = ConformerKernels.DepthwiseRows(glu, l.ConvDwWeight, l.ConvDwBias, w.ConvKernel, pad: w.ConvKernel - 1);

        var normed = LayerNormRows(conv, hidden, l.ConvNormWeight, l.ConvNormBias);
        Parallel.ForEach(normed, SiluInPlace);
        return DenseKernels.LinearBatchedRows(normed, l.ConvPw2Weight, null, hidden, hidden);
    }

    /// <summary>
    /// The keys a query may attend to, as in `asr_helpers.cpp`'s `fill_asr_chunked_attention_bias`: chunks of `rightContext + 1` frames; a query
    /// sees its own chunk and `leftContext / chunk` chunks before it.
    /// </summary>
    private static Func<int, (int From, int To)> VisibleKeys(int frames, int leftContext, int rightContext)
    {
        int chunk = rightContext + 1, leftChunks = leftContext / chunk;
        return query => (Math.Max(0, query / chunk - leftChunks) * chunk, Math.Min(frames, (query / chunk + 1) * chunk));
    }

    /// <summary>Real relative positional encoding table, matching `make_relative_positional_encoding`
    /// (direct sin/cos form, mathematically equivalent to the reference's angle-recurrence form):
    /// row p (p=0..2T-2) holds `sin/cos(offset * inv_freq[i])` for `offset = (T-1)-p`.</summary>
    private static float[][] RelativePositionalEncoding(int frames, int hidden)
    {
        int posLen = 2 * frames - 1;
        int half = hidden / 2;
        var table = new float[posLen][];
        for (int p = 0; p < posLen; p++)
        {
            var row = new float[hidden];
            double offset = (frames - 1) - p;
            for (int i = 0; i < half; i++)
            {
                double invFreq = 1.0 / Math.Pow(10000.0, 2.0 * i / hidden);
                row[2 * i] = (float)Math.Sin(offset * invFreq);
                row[2 * i + 1] = (float)Math.Cos(offset * invFreq);
            }
            table[p] = row;
        }
        return table;
    }

    private static float[][] LayerNormRows(float[][] xRows, int dim, float[] weight, float[] bias)
    {
        var output = new float[xRows.Length][];
        Parallel.For(0, xRows.Length, i => output[i] = DenseKernels.LayerNorm(xRows[i], weight, bias, NemotronAsrWeights.LayerNormEps));
        return output;
    }

    private static float[][] Add(float[][] a, float[][] b)
    {
        var output = new float[a.Length][];
        for (int i = 0; i < a.Length; i++)
        {
            var row = new float[a[i].Length];
            for (int c = 0; c < row.Length; c++) row[c] = a[i][c] + b[i][c];
            output[i] = row;
        }
        return output;
    }

    private static float[][] AddScaled(float[][] a, float[][] b, float scale)
    {
        var output = new float[a.Length][];
        for (int i = 0; i < a.Length; i++)
        {
            var row = new float[a[i].Length];
            for (int c = 0; c < row.Length; c++) row[c] = a[i][c] + b[i][c] * scale;
            output[i] = row;
        }
        return output;
    }

    private static void SiluInPlace(float[] x) => DenseKernels.SiluInPlace(x);
}
