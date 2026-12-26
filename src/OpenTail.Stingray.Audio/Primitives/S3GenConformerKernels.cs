
namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Shared math for the S3Gen-family "token -> mu conditioning" flow encoder used by both
/// Chatterbox (`Chatterbox/ChatterboxFlowEncoder.cs`, real, golden-verified against PyTorch)
/// and CosyVoice2 (`CosyVoice/CosyVoiceFlowEncoder.cs`) -- confirmed to be architecturally
/// identical by real tensor shapes during this session's CosyVoice audit (same lineage: S3Gen
/// was derived from CosyVoice's own flow encoder). Extracted after both pipelines' encoders
/// were independently ported with near-duplicate logic (`PreLookahead`, `Upsample1D`,
/// `ConformerLayer`, `RelPositionSelfAttention`, `Conv1dValid`, `EmbedAndScale`) -- keep this
/// the single source of truth for any future S3Gen-lineage flow encoder, following the same
/// pattern already established for `VitsAttentionKernels`/`DenseKernels`.
///
/// Extraction was deliberately deferred until BOTH pipelines had independently-verified
/// implementations to check against each other (Chatterbox's golden test, CosyVoice2's real-
/// weights structural test) rather than attempted while either was still unverified -- see
/// docs/audio-review-progress.md's CosyVoice section for why.
/// </summary>
public static class S3GenConformerKernels
{
    /// <summary>tokenEmb is per-position input-embedding rows, already looked up by the caller (different pipelines source their embedding table differently -- Chatterbox concatenates prompt+generated S3 tokens, CosyVoice concatenates prompt+LLM speech tokens, but the lookup itself isn't part of the shared math).</summary>
    public static (float[] Mu, int TotalFrames) Forward(IS3GenFlowEncoderWeights w, float[][] tokenEmb, bool relativePositions = false)
    {
        int dim = w.HiddenDim;
        var (x, posEmb) = EmbedAndScale(tokenEmb, w.EmbedLinearWeight, w.EmbedLinearBias, w.EmbedLnWeight, w.EmbedLnBias, dim, relativePositions);

        x = PreLookahead(x, w.PlaConv1Weight, w.PlaConv1Bias, w.PlaConv2Weight, w.PlaConv2Bias, dim);

        foreach (var layer in w.EncLayers)
            x = ConformerLayer(x, posEmb, layer, w.NumHeads, w.HeadDim, w.FfnDim);

        var upsampled = Upsample1D(x, w.UlConvWeight, w.UlConvBias, dim);
        int t2 = upsampled.Length;

        var (x2, posEmb2) = EmbedAndScale(upsampled, w.UpEmbedLinearWeight, w.UpEmbedLinearBias, w.UpEmbedLnWeight, w.UpEmbedLnBias, dim, relativePositions);

        foreach (var layer in w.UpEncLayers)
            x2 = ConformerLayer(x2, posEmb2, layer, w.NumHeads, w.HeadDim, w.FfnDim);

        Parallel.For(0, t2, i => x2[i] = DenseKernels.LayerNorm(x2[i], w.AfterNormWeight, w.AfterNormBias));
        var muRowMajor = DenseKernels.LinearBatchedRows(x2, w.EncoderProjWeight, w.EncoderProjBias, dim, w.MelChannels);

        var mu = new float[w.MelChannels * t2];
        for (int c = 0; c < w.MelChannels; c++)
            for (int i = 0; i < t2; i++)
                mu[c * t2 + i] = muRowMajor[i][c];

        return (mu, t2);
    }

    public static float[] EmbedRow(float[] table, int index, int dim)
    {
        var row = new float[dim];
        Array.Copy(table, (long)index * dim, row, 0, dim);
        return row;
    }

    /// <summary>spk_embed_affine_layer: F.normalize(embedding, dim=1) then Linear(spkEmbedDim, melChannels).</summary>
    public static float[] ProjectSpeakerEmbedding(float[] spkEmbedAffineWeight, float[] spkEmbedAffineBias, int spkEmbedDim, int melChannels, float[] xvector)
    {
        float normSq = 0f;
        for (int i = 0; i < xvector.Length; i++) normSq += xvector[i] * xvector[i];
        float invNorm = normSq > 1e-12f ? 1f / MathF.Sqrt(normSq) : 0f;
        var normalized = new float[xvector.Length];
        for (int i = 0; i < xvector.Length; i++) normalized[i] = xvector[i] * invNorm;
        return DenseKernels.Linear(normalized, spkEmbedAffineWeight, spkEmbedAffineBias, spkEmbedDim, melChannels);
    }

    private static (float[][] X, float[][] PosEmb) EmbedAndScale(float[][] input, float[] linW, float[] linB, float[] lnW, float[] lnB, int dim, bool relativePositions)
    {
        int t = input.Length;
        float xscale = MathF.Sqrt(dim);
        var x = DenseKernels.LinearBatchedRows(input, linW, linB, dim, dim);
        Parallel.For(0, t, i =>
        {
            x[i] = DenseKernels.LayerNorm(x[i], lnW, lnB);
            TensorPrimitives.Multiply(x[i], xscale, x[i]);
        });

        if (relativePositions) return (x, RelativePositionEncoding(t, dim));
        var posEmb = new float[t][];
        for (int pos = 0; pos < t; pos++)
            posEmb[pos] = SinusoidalPositionEncoding(pos, dim);
        return (x, posEmb);
    }

    // CosyVoice 2 uses ESPnet relative positions in descending order from t-1 to -(t-1).
    // ConformerKernels.RelPosAttention applies the corresponding relative shift.
    internal static float[][] RelativePositionEncoding(int t, int dim)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(t, 1);
        var positions = new float[2 * t - 1][];
        for (int i = 0; i < positions.Length; i++)
            positions[i] = SinusoidalPositionEncoding(t - 1 - i, dim);
        return positions;
    }

    private static float[] SinusoidalPositionEncoding(int position, int dim)
    {
        var pe = new float[dim];
        for (int i = 0; i < dim; i += 2)
        {
            double divTerm = Math.Exp(i * (-Math.Log(10000.0) / dim));
            pe[i] = (float)Math.Sin(position * divTerm);
            if (i + 1 < dim) pe[i + 1] = (float)Math.Cos(position * divTerm);
        }
        return pe;
    }

    private static float[][] PreLookahead(float[][] x, float[] conv1W, float[] conv1B, float[] conv2W, float[] conv2B, int dim)
    {
        int t = x.Length;

        var input = new float[dim * t];
        for (int c = 0; c < dim; c++)
            for (int ti = 0; ti < t; ti++)
                input[c * t + ti] = x[ti][c];

        // Four taps that look three frames ahead, then three causal ones.
        var afterConv1 = HifiGanKernels.Conv1dPadded(input, dim, t, conv1W, conv1B, dim, kernel: 4, dilation: 1, pad: 0);
        for (int i = 0; i < afterConv1.Length; i++)
            if (afterConv1[i] < 0f) afterConv1[i] *= 0.01f; // leaky_relu

        var afterConv2 = HifiGanKernels.Conv1dPadded(afterConv1, dim, t, conv2W, conv2B, dim, kernel: 3, dilation: 1, pad: 2);

        var output = new float[t][];
        for (int ti = 0; ti < t; ti++)
        {
            var row = new float[dim];
            for (int c = 0; c < dim; c++) row[c] = afterConv2[c * t + ti] + x[ti][c];
            output[ti] = row;
        }
        return output;
    }

    private static float[][] Upsample1D(float[][] x, float[] convW, float[] convB, int dim)
    {
        int t = x.Length;
        int t2 = t * 2;

        var upsampled = new float[dim * t2];
        for (int c = 0; c < dim; c++)
            for (int ti = 0; ti < t2; ti++)
                upsampled[c * t2 + ti] = x[ti / 2][c];

        var afterConv = HifiGanKernels.Conv1dPadded(upsampled, dim, t2, convW, convB, dim, kernel: 5, dilation: 1, pad: 4); // causal

        var output = new float[t2][];
        for (int ti = 0; ti < t2; ti++)
        {
            var row = new float[dim];
            for (int c = 0; c < dim; c++) row[c] = afterConv[c * t2 + ti];
            output[ti] = row;
        }
        return output;
    }

    private static float[][] ConformerLayer(float[][] x, float[][] posEmb, IS3GenConformerLayerWeights lw, int heads, int headDim, int ffnDim)
    {
        int t = x.Length;
        int dim = heads * headDim;

        var normed = new float[t][];
        Parallel.For(0, t, i =>
        {
            normed[i] = DenseKernels.LayerNorm(x[i], lw.NormMhaWeight, lw.NormMhaBias);
        });

        var attnOut = RelPositionSelfAttention(normed, posEmb, lw, heads, headDim);

        var afterAttn = new float[t][];
        for (int i = 0; i < t; i++)
        {
            var row = new float[dim];
            for (int d = 0; d < dim; d++) row[d] = x[i][d] + attnOut[i][d];
            afterAttn[i] = row;
        }

        var output = new float[t][];
        Parallel.For(0, t, i => output[i] = DenseKernels.LayerNorm(afterAttn[i], lw.NormFfWeight, lw.NormFfBias));
        output = DenseKernels.LinearBatchedRows(output, lw.Ff1Weight, lw.Ff1Bias, dim, ffnDim);
        Parallel.For(0, t, i => DenseKernels.SiluInPlace(output[i]));
        output = DenseKernels.LinearBatchedRows(output, lw.Ff2Weight, lw.Ff2Bias, ffnDim, dim);
        for (int i = 0; i < t; i++) TensorPrimitives.Add(output[i], afterAttn[i], output[i]);
        return output;
    }

    /// <summary>RelPositionMultiHeadedAttention, specialized for pos_emb length == key length (the case this encoder always hits, in both pipelines), so `rel_shift` is skipped.</summary>
    private static float[][] RelPositionSelfAttention(float[][] x, float[][] posEmb, IS3GenConformerLayerWeights lw, int heads, int headDim)
    {
        int dim = heads * headDim;
        var q = DenseKernels.LinearBatchedRows(x, lw.QWeight, lw.QBias, dim, dim);
        var k = DenseKernels.LinearBatchedRows(x, lw.KWeight, lw.KBias, dim, dim);
        var v = DenseKernels.LinearBatchedRows(x, lw.VWeight, lw.VBias, dim, dim);
        var p = DenseKernels.LinearBatchedRows(posEmb, lw.PosWeight, null, dim, dim);
        var context = ConformerKernels.RelPosAttention(q, k, v, p, lw.PosBiasU, lw.PosBiasV, heads, headDim);
        return DenseKernels.LinearBatchedRows(context, lw.OutWeight, lw.OutBias, dim, dim);
    }
}

/// <summary>One S3Gen-family Conformer block's weights: rel-pos self-attention (untied u/v biases) + Swish FFN, no macaron, no conv module.</summary>
public interface IS3GenConformerLayerWeights
{
    float[] NormMhaWeight { get; }
    float[] NormMhaBias { get; }
    float[] QWeight { get; }
    float[] QBias { get; }
    float[] KWeight { get; }
    float[] KBias { get; }
    float[] VWeight { get; }
    float[] VBias { get; }
    float[] OutWeight { get; }
    float[] OutBias { get; }
    float[] PosWeight { get; }
    float[] PosBiasU { get; }
    float[] PosBiasV { get; }
    float[] NormFfWeight { get; }
    float[] NormFfBias { get; }
    float[] Ff1Weight { get; }
    float[] Ff1Bias { get; }
    float[] Ff2Weight { get; }
    float[] Ff2Bias { get; }
}

/// <summary>Top-level weights an S3Gen-family flow encoder needs, independent of which format (GGUF, safetensors, ...) they were loaded from.</summary>
public interface IS3GenFlowEncoderWeights
{
    int HiddenDim { get; }
    int NumHeads { get; }
    int HeadDim { get; }
    int FfnDim { get; }
    int MelChannels { get; }
    float[] EmbedLinearWeight { get; }
    float[] EmbedLinearBias { get; }
    float[] EmbedLnWeight { get; }
    float[] EmbedLnBias { get; }
    float[] PlaConv1Weight { get; }
    float[] PlaConv1Bias { get; }
    float[] PlaConv2Weight { get; }
    float[] PlaConv2Bias { get; }
    float[] UlConvWeight { get; }
    float[] UlConvBias { get; }
    float[] UpEmbedLinearWeight { get; }
    float[] UpEmbedLinearBias { get; }
    float[] UpEmbedLnWeight { get; }
    float[] UpEmbedLnBias { get; }
    float[] AfterNormWeight { get; }
    float[] AfterNormBias { get; }
    float[] EncoderProjWeight { get; }
    float[] EncoderProjBias { get; }
    IS3GenConformerLayerWeights[] EncLayers { get; }
    IS3GenConformerLayerWeights[] UpEncLayers { get; }
}
