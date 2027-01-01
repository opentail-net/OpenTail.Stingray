using System.Numerics.Tensors;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Shared math kernels for the VITS family of TTS models (Piper, MeloTTS, and any future
/// VITS/VITS2-derived pipeline): windowed relative-position self-attention (Shaw et al. 2018
/// style, as used by VITS's `attentions.py` MultiHeadAttention), 1x1/"same"-padded Conv1d,
/// and channel-first LayerNorm. Extracted from the original Piper-only implementation so later
/// VITS-family ports (MeloTTS) don't hand-roll a second copy of the same math -- keep this the
/// single source of truth for these primitives across all VITS-derived pipelines.
/// </summary>
public static class VitsAttentionKernels
{
    /// <summary>
    /// Windowed relative-position multi-head self-attention over a channel-first [dim, t] input.
    /// Mathematically equivalent to VITS's `_get_relative_embeddings` + skew/unskew trick: for
    /// each (query i, key j) pair, the relative bias term uses embRelK/embRelV[clamp(j-i,
    /// -window, window)], contributing ZERO when |j-i| &gt; window (not clamped-to-edge).
    /// convQ/K/V/O are kernel=1 conv (i.e. per-timestep Linear) weights, [dim, dim] row-major.
    /// embRelK/embRelV are [2*window+1, headDim].
    /// </summary>
    public static float[] RelPositionSelfAttention(
        float[] x, int t, int dim, int heads, int window,
        float[] convQWeight, float[] convQBias,
        float[] convKWeight, float[] convKBias,
        float[] convVWeight, float[] convVBias,
        float[] convOWeight, float[] convOBias,
        float[] embRelK, float[] embRelV)
    {
        var rows = Transpose(x, dim, t);
        var q = LinearRows(rows, dim, t, convQWeight, convQBias, dim);
        var k = LinearRows(rows, dim, t, convKWeight, convKBias, dim);
        var v = LinearRows(rows, dim, t, convVWeight, convVBias, dim);
        var context = new float[t * dim];
        AttendKnowingDistance(q, k, v, context, t, heads, dim / heads, window, embRelK, embRelV);
        return Transpose(LinearRows(context, dim, t, convOWeight, convOBias, dim), t, dim);
    }

    /// <summary>The attention of <see cref="RelPositionSelfAttention"/> alone, over rows [t, heads * headDim].</summary>
    internal static void AttendKnowingDistance(float[] q, float[] k, float[] v, float[] output, int t, int heads, int headDim, int window, float[] embRelK, float[] embRelV)
    {
        int dim = heads * headDim;
        float scale = 1f / MathF.Sqrt(headDim);
        PackedAttention.Run(q, k, v, output, t, t, heads, headDim,
            edit: (h, i, scores) =>
            {
                var query = q.AsSpan(i * dim + h * headDim, headDim);
                for (int j = Math.Max(0, i - window); j <= Math.Min(t - 1, i + window); j++)
                    scores[j] += scale * TensorPrimitives.Dot(query, embRelK.AsSpan((j - i + window) * headDim, headDim));
            },
            addValues: (_, i, weights, result) =>
            {
                for (int j = Math.Max(0, i - window); j <= Math.Min(t - 1, i + window); j++)
                    TensorPrimitives.MultiplyAdd(embRelV.AsSpan((j - i + window) * headDim, headDim), weights[j], result, result);
            });
    }

    /// <summary>Per-timestep 1x1 conv (a Linear applied independently at every timestep), input/output channel-first.</summary>
    public static float[] Conv1x1(float[] input, int inCh, int t, float[] weight, float[] bias, int outCh) =>
        Transpose(LinearRows(Transpose(input, inCh, t), inCh, t, weight, bias, outCh), t, outCh);

    /// <summary>[t, inDim] to [t, outDim].</summary>
    internal static float[] LinearRows(float[] rows, int inDim, int t, float[] weight, float[]? bias, int outDim)
    {
        var output = new float[t * outDim];
        DenseKernels.LinearBatchedNoBias(rows, weight, output, t, inDim, outDim);
        if (bias is null) return output;
        for (int i = 0; i < t; i++)
        {
            var row = output.AsSpan(i * outDim, outDim);
            TensorPrimitives.Add(row, bias.AsSpan(0, outDim), row);
        }
        return output;
    }

    /// <summary>[a, b] to [b, a].</summary>
    internal static float[] Transpose(float[] x, int a, int b)
    {
        var output = new float[a * b];
        for (int i = 0; i < a; i++)
        {
            var row = x.AsSpan(i * b, b);
            for (int j = 0; j < row.Length; j++) output[j * a + i] = row[j];
        }
        return output;
    }

    /// <summary>"Same"-padded Conv1d (odd kernel, pad = kernel/2), channel-first in/out.</summary>
    public static float[] Conv1dSamePad(float[] input, int inCh, int t, float[] weight, float[] bias, int outCh, int kernel) =>
        HifiGanKernels.Conv1dPadded(input, inCh, t, weight, bias, outCh, kernel, dilation: 1, pad: kernel / 2);

    public static float[] LayerNormChannelFirst(float[] x, int ch, int t, float[] gamma, float[] beta, float eps = 1e-5f)
    {
        // Whole rows of time steps at once; one step at a time jumps through memory for every channel.
        float[] mean = new float[t], inverse = new float[t], output = new float[ch * t];
        for (int c = 0; c < ch; c++) TensorPrimitives.Add(mean, x.AsSpan(c * t, t), mean);
        TensorPrimitives.Divide(mean, ch, mean);
        for (int c = 0; c < ch; c++)
        {
            var row = output.AsSpan(c * t, t);
            TensorPrimitives.Subtract(x.AsSpan(c * t, t), mean, row);
            TensorPrimitives.MultiplyAdd(row, row, inverse, inverse);
        }
        for (int i = 0; i < t; i++) inverse[i] = 1f / MathF.Sqrt(inverse[i] / ch + eps);
        for (int c = 0; c < ch; c++)
        {
            var row = output.AsSpan(c * t, t);
            TensorPrimitives.Multiply(row, inverse, row);
            TensorPrimitives.Multiply(row, gamma[c], row);
            TensorPrimitives.Add(row, beta[c], row);
        }
        return output;
    }

    /// <summary>
    /// The WaveNet block of the VITS flows: per layer a "same" convolution to twice the channels, tanh of one half times the sigmoid of the
    /// other, and a 1x1 convolution to a residual and a skip part (the last layer gives only the skip part). Dilation 1.
    /// <paramref name="condition"/> is added before the gate: 2 * hidden values per layer, the same at every time step.
    /// </summary>
    public static float[] WaveNet(float[] x, int hidden, int t, float[][] inWeight, float[][] inBias, float[][] resSkipWeight, float[][] resSkipBias,
        int kernel, float[]? condition = null)
    {
        int size = hidden * t;
        float[] output = new float[size], current = x;
        for (int layer = 0; layer < inWeight.Length; layer++)
        {
            var both = HifiGanKernels.Conv1dSamePad(current, hidden, t, inWeight[layer], inBias[layer], 2 * hidden, kernel);
            for (int c = 0; condition is not null && c < 2 * hidden; c++)
            {
                var row = both.AsSpan(c * t, t);
                TensorPrimitives.Add(row, condition[layer * 2 * hidden + c], row);
            }
            var gated = new float[size];
            var sigmoid = both.AsSpan(size, size);
            TensorPrimitives.Tanh(both.AsSpan(0, size), gated);
            TensorPrimitives.Sigmoid(sigmoid, sigmoid);
            TensorPrimitives.Multiply(gated, sigmoid, gated);

            bool last = layer == inWeight.Length - 1;
            var resSkip = Conv1x1(gated, hidden, t, resSkipWeight[layer], resSkipBias[layer], last ? hidden : 2 * hidden);
            TensorPrimitives.Add(output, resSkip.AsSpan(last ? 0 : size, size), output);
            if (last) break;
            var next = new float[size];
            TensorPrimitives.Add(current, resSkip.AsSpan(0, size), next);
            current = next;
        }
        return output;
    }

    public static void SoftmaxInPlace(float[] scores)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < scores.Length; i++) if (scores[i] > max) max = scores[i];
        float sum = 0f;
        for (int i = 0; i < scores.Length; i++)
        {
            float e = MathF.Exp(scores[i] - max);
            scores[i] = e;
            sum += e;
        }
        float invSum = 1f / sum;
        for (int i = 0; i < scores.Length; i++) scores[i] *= invSum;
    }
}
