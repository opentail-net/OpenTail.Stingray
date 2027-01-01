
namespace OpenTail.Stingray.Audio.Parakeet;

/// <summary>
/// NVIDIA NeMo Parakeet/Canary-CTC FastConformer acoustic encoder: dw_striding 8x subsampling
/// front-end, 24x Conformer blocks (macaron FFN, Transformer-XL rel-pos self-attention with
/// untied u/v biases, GLU depthwise-conv module), CTC head. Ported directly from
/// `examples/crispasr/src/core/fastconformer.h` (`build_pre_encode`/`build_block`) and
/// `canary_ctc.cpp` -- see docs/audio-review-progress.md's Parakeet section for the full
/// per-tensor derivation this was written against. NOT YET golden-verified against a real
/// oracle run (no crispasr build/dump done yet this iteration) -- treat as structurally
/// complete but numerically unconfirmed until that happens.
/// </summary>
public static class ParakeetConformerEncoder
{
    /// <summary>
    /// mel is channel-first-by-frame [T, NMels] (row-major, frame-major -- mel[t*NMels+f]),
    /// as produced by <see cref="ParakeetMelExtractor"/>. Returns per-frame encoder hidden
    /// states [TEnc][HiddenDim] and CTC logits [TEnc][VocabSize+1].
    /// </summary>
    public static (float[][] Hidden, float[][]? CtcLogits, int TEnc) Forward(ParakeetWeights w, float[] mel, int tMel)
    {
        var (sub, tEnc) = Subsample(w, mel, tMel);
        if (w.ScaleInput)
        {
            float scale = MathF.Sqrt(w.HiddenDim);
            foreach (var row in sub)
                System.Numerics.Tensors.TensorPrimitives.Multiply(row, scale, row);
        }

        var posEnc = SinusoidalRelPosTable(tEnc, w.HiddenDim);

        var x = sub;
        foreach (var layer in w.Layers)
            x = ConformerBlock(w, layer, x, posEnc, tEnc);

        if (w.Ctc is null) return (x, null, tEnc);
        var logits = Batched(x, w.Ctc);

        return (x, logits, tEnc);
    }

    /// <summary>An eighth of the frames (and of the bands: 80 to 10), or a quarter in the older Conformer, projected to the encoder's width.</summary>
    private static (float[][] X, int TEnc) Subsample(ParakeetWeights w, float[] mel, int tMel)
    {
        if (w.SubsampleFactor == 4)
        {
            float[] quarter = ConformerKernels.SubsampleByFour(mel, tMel, w.NMels, w.PreConv0Weight, w.PreConv0Bias, w.PreConv2Weight, w.PreConv2Bias, HifiGanKernels.ReluInPlace, out int steps);
            return (Batched(quarter, steps, w.PreOut), steps);
        }
        var rows = ConformerKernels.Subsample(mel, tMel, w.NMels, new(w.PreConv0Weight, w.PreConv0Bias, w.PreConv2Weight, w.PreConv2Bias, w.PreConv3Weight!, w.PreConv3Bias!,
            w.PreConv5Weight!, w.PreConv5Bias!, w.PreConv6Weight!, w.PreConv6Bias!), HifiGanKernels.ReluInPlace, pad: 1, padEnd: 1, out int frames);
        return (Batched(rows, frames, w.PreOut), frames);
    }

    // -----------------------------------------------------------------
    // Positional encoding: sinusoidal, length 2T-1, positions descending from +(T-1) to -(T-1).
    // Returned as posEnc[p][dim] for p = 0..2T-2 (p=T-1 is the zero-offset row).
    // -----------------------------------------------------------------
    private static float[][] SinusoidalRelPosTable(int t, int dim)
    {
        int len = 2 * t - 1;
        var table = new float[len][];
        for (int p = 0; p < len; p++)
        {
            float pos = t - 1 - p;
            var row = new float[dim];
            for (int i = 0; i < dim; i += 2)
            {
                double div = Math.Exp(-Math.Log(10000.0) * i / dim);
                row[i] = (float)Math.Sin(pos * div);
                if (i + 1 < dim) row[i + 1] = (float)Math.Cos(pos * div);
            }
            table[p] = row;
        }
        return table;
    }

    // -----------------------------------------------------------------
    // Conformer block: FFN1(0.5) -> rel-pos self-attn -> conv module -> FFN2(0.5) -> LayerNorm.
    // -----------------------------------------------------------------
    private static float[][] ConformerBlock(ParakeetWeights w, ParakeetConformerLayer l, float[][] x, float[][] posEnc, int t)
    {
        int dim = w.HiddenDim;

        // FFN1 (macaron, half-step). Per-frame work is independent (dim<->ff matmuls dominate
        // cost here: T frames x 24 layers x 2 matmuls of ~1024x4096), so parallelize across
        // frames rather than leaving this as a serial loop.
        var afterFf1 = FeedForward(x, l.NormFf1Weight, l.NormFf1Bias, l.Ff1Linear1, l.Ff1Linear2, dim);

        // Self-attention (rel-pos, untied u/v, full Transformer-XL rel_shift)
        var attnOut = RelPosSelfAttention(w, l, afterFf1, posEnc, t);
        var afterAttn = new float[t][];
        for (int i = 0; i < t; i++)
        {
            var row = new float[dim];
            for (int d = 0; d < dim; d++) row[d] = afterFf1[i][d] + attnOut[i][d];
            afterAttn[i] = row;
        }

        // Conv module
        var convOut = ConvModule(w, l, afterAttn, t);
        var afterConv = new float[t][];
        for (int i = 0; i < t; i++)
        {
            var row = new float[dim];
            for (int d = 0; d < dim; d++) row[d] = afterAttn[i][d] + convOut[i][d];
            afterConv[i] = row;
        }

        // FFN2 (macaron, half-step), same per-frame independence as FFN1 above.
        var afterFf2 = FeedForward(afterConv, l.NormFf2Weight, l.NormFf2Bias, l.Ff2Linear1, l.Ff2Linear2, dim);
        var output = new float[t][];
        Parallel.For(0, t, i => output[i] = LayerNorm(afterFf2[i], l.NormOutWeight, l.NormOutBias));
        return output;
    }

    /// <summary>Macaron half-step FFN over all frames: x + 0.5 * linear2(silu(linear1(LN(x)))). The linears run as one
    /// batched SGEMM over the frames instead of a matvec per frame (which re-read each weight matrix T times).</summary>
    private static float[][] FeedForward(float[][] x, float[] normW, float[] normB, ParakeetLinear linear1, ParakeetLinear linear2, int dim)
    {
        int t = x.Length;
        var normed = new float[t][];
        Parallel.For(0, t, i => normed[i] = LayerNorm(x[i], normW, normB));
        var h1 = Batched(normed, linear1);
        Parallel.For(0, t, i => SiluInPlace(h1[i]));
        var h2 = Batched(h1, linear2);
        var output = new float[t][];
        Parallel.For(0, t, i =>
        {
            var row = new float[dim];
            for (int d = 0; d < dim; d++) row[d] = x[i][d] + 0.5f * h2[i][d];
            output[i] = row;
        });
        return output;
    }

    private static float[][] RelPosSelfAttention(ParakeetWeights w, ParakeetConformerLayer l, float[][] x, float[][] posEnc, int t)
    {
        int dim = w.HiddenDim;
        int heads = w.NumHeads;
        int headDim = w.HeadDim;

        // Q/K/V projection: T independent dim x dim matmuls -- parallelize across frames.
        var normed = new float[t][];
        Parallel.For(0, t, i => normed[i] = LayerNorm(x[i], l.NormAttnWeight, l.NormAttnBias));
        var q = Batched(normed, l.AttnQ);
        var k = Batched(normed, l.AttnK);
        var v = Batched(normed, l.AttnV);

        // Rel-pos projection: 2T-1 independent dim x dim matmuls, same per-layer cost class as
        // Q/K/V above -- also worth parallelizing rather than leaving serial.
        var r = Batched(posEnc, l.AttnPos);

        var output = ConformerKernels.RelPosAttention(q, k, v, r, l.AttnPosBiasU, l.AttnPosBiasV, heads, headDim);
        return Batched(output, l.AttnOut);
    }

    /// <summary>LN -> pw1(d->2d) -> GLU (first_half * sigmoid(second_half), matches ggml_siglu_swapped/PyTorch F.glu) -> depthwise conv1d (BN-folded) -> SiLU -> pw2(d->d).</summary>
    private static float[][] ConvModule(ParakeetWeights w, ParakeetConformerLayer l, float[][] x, int t)
    {
        int dim = w.HiddenDim;
        int kernel = w.ConvKernel;
        int pad = (kernel - 1) / 2;

        // pw1 (dim -> 2*dim matmul, T independent frames) dominates this stage's cost.
        var normedConv = new float[t][];
        Parallel.For(0, t, i => normedConv[i] = LayerNorm(x[i], l.NormConvWeight, l.NormConvBias));
        var pw1All = Batched(normedConv, l.ConvPw1);
        var glu = ConformerKernels.Glu(pw1All);
        var dwOut = ConformerKernels.DepthwiseRows(glu, l.ConvDwWeight, l.ConvDwBias, kernel, pad);

        // pw2 (dim -> dim matmul, T independent frames).
        Parallel.For(0, t, i => SiluInPlace(dwOut[i]));
        return Batched(dwOut, l.ConvPw2);
    }

    private static void SiluInPlace(float[] x) => DenseKernels.SiluInPlace(x);

    /// <summary>All frames through one packed linear as a single batched SGEMM.</summary>
    private static float[][] Batched(float[][] rows, ParakeetLinear linear)
    {
        int inDim = linear.InDim;
        var x = new float[rows.Length * inDim];
        for (int r = 0; r < rows.Length; r++) rows[r].AsSpan(0, inDim).CopyTo(x.AsSpan(r * inDim, inDim));
        return Batched(x, rows.Length, linear);
    }

    private static float[][] Batched(float[] x, int m, ParakeetLinear linear)
    {
        int outDim = linear.OutDim;
        var y = new float[m * outDim];
        linear.Forward(x, y, m);
        var output = new float[m][];
        for (int r = 0; r < m; r++) output[r] = y.AsSpan(r * outDim, outDim).ToArray();
        return output;
    }

    private static float[] LayerNorm(float[] x, float[] weight, float[] bias) =>
        DenseKernels.LayerNorm(x, weight, bias, ParakeetWeights.LayerNormEps);
}
