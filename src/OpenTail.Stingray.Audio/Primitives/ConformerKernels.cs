using System.Buffers;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>What the FastConformer listeners (Parakeet, Nemotron, Cohere Transcribe) share. Rows are frames.</summary>
public static unsafe class ConformerKernels
{
    /// <summary>
    /// Transformer-XL attention with untied biases: score(i, j) = ((q_i + u) k_j + (q_i + v) r_(t-1-i+j)) / sqrt(headDim), softmax over j, then
    /// the weighted sum of <paramref name="v"/>. Three packed matrix products per head; row i of the second one, over all 2t-1 positions,
    /// holds its t scores from column t-1-i on.
    /// </summary>
    /// <param name="r">The projected positions: 2t-1 rows from offset t-1 down to -(t-1).</param>
    /// <param name="keys">The keys a query may see, from the first up to but not including the second; all when left out.</param>
    /// <returns>[t][heads * headDim], before the output projection.</returns>
    public static float[][] RelPosAttention(float[][] q, float[][] k, float[][] v, float[][] r, float[] biasU, float[] biasV,
        int heads, int headDim, Func<int, (int From, int To)>? keys = null)
    {
        int t = q.Length, positions = 2 * t - 1;
        if (r.Length != positions) throw new ArgumentException($"{t} frames need {positions} positions, not {r.Length}.", nameof(r));
        float scale = 1f / MathF.Sqrt(headDim);
        var context = new float[t][];
        for (int i = 0; i < t; i++) context[i] = new float[heads * headDim];
        Parallel.For(0, heads, h =>
        {
            int off = h * headDim;
            var pool = ArrayPool<float>.Shared;
            float[] own = pool.Rent(positions * headDim), content = pool.Rent(t * t), position = pool.Rent(t * positions), result = pool.Rent(t * headDim);
            fixed (float* pOwn = own, pContent = content, pPosition = position, pResult = result)
            {
                Product(q, biasU, k, t, pContent);
                Product(q, biasV, r, positions, pPosition);
                for (int i = 0; i < t; i++)
                {
                    var row = content.AsSpan(i * t, t);
                    var (from, to) = keys?.Invoke(i) ?? (0, t);
                    var scores = row[from..to];
                    TensorPrimitives.Add(scores, position.AsSpan(i * positions + t - 1 - i + from, to - from), scores);
                    TensorPrimitives.Subtract(scores, TensorPrimitives.Max<float>(scores), scores);
                    TensorPrimitives.Multiply(scores, scale, scores);
                    ExpKernels.ExpInPlace(scores);
                    TensorPrimitives.Multiply(scores, 1f / TensorPrimitives.Sum<float>(scores), scores);
                    row[..from].Clear();
                    row[to..].Clear();
                }
                // context = scores V: the values as [headDim outputs, t inputs].
                Rows(v, null, t, own);
                Multiply(pResult, pContent, pOwn, t, headDim, t, rowStride: 1, columnStride: headDim);
                for (int i = 0; i < t; i++) result.AsSpan(i * headDim, headDim).CopyTo(context[i].AsSpan(off));

                void Product(float[][] queries, float[] bias, float[][] others, int count, float* output)
                {
                    Rows(others, null, count, own);
                    float[] biased = pool.Rent(t * headDim);
                    Rows(queries, bias, t, biased);
                    fixed (float* pQ = biased, pK = own) Multiply(output, pQ, pK, t, count, headDim, rowStride: headDim, columnStride: 1);
                    pool.Return(biased);
                }

                void Rows(float[][] source, float[]? bias, int count, float[] target)
                {
                    for (int i = 0; i < count; i++)
                    {
                        var to = target.AsSpan(i * headDim, headDim);
                        source[i].AsSpan(off, headDim).CopyTo(to);
                        if (bias is not null) TensorPrimitives.Add(to, bias.AsSpan(off, headDim), to);
                    }
                }
            }
            foreach (float[] rented in new[] { own, content, position, result }) pool.Return(rented);
        });
        return context;
    }

    /// <summary>output[m, n] = input[m, inner] times W^T, where W[row, column] is <c>w[row * rowStride + column * columnStride]</c>, on the calling thread.</summary>
    private static void Multiply(float* output, float* input, float* w, int m, int n, int inner, int rowStride, int columnStride)
    {
        if (PackedSgemmF32.IsSupported)
        {
            float* packed = PackedSgemmF32.PackWeightsStrided(w, n, inner, rowStride, columnStride);
            PackedSgemmF32.GemmSerial(output, input, packed, null, m, n, inner);
            NativeMemory.AlignedFree(packed);
            return;
        }
        for (int i = 0; i < m; i++)
            for (int row = 0; row < n; row++)
            {
                float sum = 0;
                for (int c = 0; c < inner; c++) sum += input[(long)i * inner + c] * w[(long)row * rowStride + (long)c * columnStride];
                output[(long)i * n + row] = sum;
            }
    }

    /// <summary>
    /// Depthwise Conv1d over frames, zeros beyond both ends: output[i][d] = bias[d] + the sum over taps of weight[d, tap] * x[i - pad + tap][d].
    /// </summary>
    public static float[][] DepthwiseRows(float[][] x, float[] weight, float[]? bias, int kernel, int pad)
    {
        int t = x.Length, dim = x[0].Length;
        var taps = new float[kernel * dim]; // [tap, channel], so that a tap is one multiply-add over a whole frame
        for (int d = 0; d < dim; d++)
            for (int tap = 0; tap < kernel; tap++) taps[tap * dim + d] = weight[d * kernel + tap];
        var output = new float[t][];
        Parallel.For(0, t, i =>
        {
            var row = new float[dim];
            bias?.AsSpan(0, dim).CopyTo(row);
            for (int tap = Math.Max(0, pad - i); tap < kernel && i - pad + tap < t; tap++)
                TensorPrimitives.MultiplyAdd(x[i - pad + tap].AsSpan(0, dim), taps.AsSpan(tap * dim, dim), row, row);
            output[i] = row;
        });
        return output;
    }

    /// <summary>As the jagged one, over <paramref name="rows"/> frames that lie one after the other, into <paramref name="output"/>.</summary>
    public static void DepthwiseRows(float[] x, float[] output, int rows, float[] weight, float[]? bias, int kernel, int pad)
    {
        int dim = weight.Length / kernel;
        var taps = new float[kernel * dim];
        for (int d = 0; d < dim; d++)
            for (int tap = 0; tap < kernel; tap++) taps[tap * dim + d] = weight[d * kernel + tap];
        SimdKernels.ParallelForCapped(0, rows, i =>
        {
            var row = output.AsSpan(i * dim, dim);
            if (bias is null) row.Clear();
            else bias.CopyTo(row);
            for (int tap = Math.Max(0, pad - i); tap < kernel && i - pad + tap < rows; tap++)
                TensorPrimitives.MultiplyAdd(x.AsSpan((i - pad + tap) * dim, dim), taps.AsSpan(tap * dim, dim), row, row);
        });
    }

    /// <summary>GLU over frames of 2 * dim values: the first half times the sigmoid of the second.</summary>
    public static float[][] Glu(float[][] x)
    {
        var output = new float[x.Length][];
        Parallel.For(0, x.Length, i =>
        {
            int dim = x[i].Length / 2;
            var row = new float[dim];
            TensorPrimitives.Sigmoid(x[i].AsSpan(dim, dim), row);
            TensorPrimitives.Multiply(x[i].AsSpan(0, dim), row, row);
            output[i] = row;
        });
        return output;
    }

    /// <summary>As the jagged one, over <paramref name="rows"/> frames that lie one after the other, [rows, 2 * dim] to [rows, dim].</summary>
    public static void Glu(float[] x, float[] output, int rows, int dim) => SimdKernels.ParallelForCapped(0, rows, i =>
    {
        var row = output.AsSpan(i * dim, dim);
        TensorPrimitives.Sigmoid(x.AsSpan((2 * i + 1) * dim, dim), row);
        TensorPrimitives.Multiply(x.AsSpan(2 * i * dim, dim), row, row);
    });

    /// <summary>
    /// A batch norm after a convolution only multiplies each output channel and adds to it, so both go into the convolution's own weights [channel, ...] and bias.
    /// </summary>
    public static (float[] Weight, float[] Bias) FoldBatchNorm(float[] weight, float[]? bias, float[] normWeight, float[] normBias, float[] mean, float[] variance, float eps)
    {
        int each = weight.Length / normWeight.Length;
        var (foldedWeight, foldedBias) = (new float[weight.Length], new float[normWeight.Length]);
        for (int c = 0; c < normWeight.Length; c++)
        {
            float scale = normWeight[c] / MathF.Sqrt(variance[c] + eps);
            TensorPrimitives.Multiply(weight.AsSpan(c * each, each), scale, foldedWeight.AsSpan(c * each, each));
            foldedBias[c] = (bias is null ? 0f : scale * bias[c]) - mean[c] * scale + normBias[c];
        }
        return (foldedWeight, foldedBias);
    }

    /// <summary>The weights of <see cref="Subsample"/>: a 3 x 3 convolution, then twice a 3 x 3 filter per channel and a mix of the channels.</summary>
    public readonly record struct SubsamplingWeights(float[] Conv, float[] ConvBias, float[] FiltersA, float[] FiltersABias, float[] MixA, float[] MixABias,
        float[] FiltersB, float[] FiltersBBias, float[] MixB, float[] MixBBias);

    /// <summary>
    /// The front end that NVIDIA calls dw_striding: three steps of 2 over time and frequency, each followed by <paramref name="activation"/>.
    /// <paramref name="mel"/> is [frames, bands]; the result has an eighth of the frames, [frames, channels * bands / 8] with the channels' bands next to each other.
    /// <paramref name="pad"/> zeros go before both axes, <paramref name="padEnd"/> after.
    /// </summary>
    public static float[] Subsample(float[] mel, int frames, int bands, in SubsamplingWeights w, Action<float[]> activation, int pad, int padEnd, out int outFrames)
    {
        int channels = w.ConvBias.Length;
        float[] x = Conv2d(mel, 1, frames, bands, w.Conv, w.ConvBias, channels, kernel: 3, stride: 2, pad, padEnd, out int height, out int width);
        activation(x);
        foreach (var (filters, filtersBias, mix, mixBias) in new[] { (w.FiltersA, w.FiltersABias, w.MixA, w.MixABias), (w.FiltersB, w.FiltersBBias, w.MixB, w.MixBBias) })
        {
            x = DepthwiseConv2d(x, channels, height, width, filters, filtersBias, kernel: 3, stride: 2, pad, padEnd, out height, out width);
            x = HifiGanKernels.Conv1dPadded(x, channels, height * width, mix, mixBias, channels, kernel: 1, dilation: 1, pad: 0); // every place of the image is one time step
            activation(x);
        }
        outFrames = height;
        return StepByStep(x, channels, height, width);
    }

    /// <summary>The front end of the older Conformer: two convolutions over all channels, each at half the length and half the bands. The result is [frames, channels * bands].</summary>
    public static float[] SubsampleByFour(float[] mel, int frames, int bands, float[] first, float[] firstBias, float[] second, float[] secondBias, Action<float[]> activation, out int outFrames)
    {
        int channels = firstBias.Length;
        float[] x = Conv2d(mel, 1, frames, bands, first, firstBias, channels, kernel: 3, stride: 2, pad: 1, padEnd: 1, out int height, out int width);
        activation(x);
        x = Conv2d(x, channels, height, width, second, secondBias, channels, kernel: 3, stride: 2, pad: 1, padEnd: 1, out height, out width);
        activation(x);
        outFrames = height;
        return StepByStep(x, channels, height, width);
    }

    /// <summary>From [channel, frame, band] to [frame, channel * band].</summary>
    private static float[] StepByStep(float[] x, int channels, int height, int width)
    {
        var output = new float[x.Length];
        for (int c = 0; c < channels; c++)
            for (int t = 0; t < height; t++) x.AsSpan((c * height + t) * width, width).CopyTo(output.AsSpan((t * channels + c) * width));
        return output;
    }

    /// <summary>
    /// Conv2d with every input channel, [channel, height, width], as one matrix product: each tap of each input channel becomes a channel of its
    /// own at the output's size, in the weight's order [out, in, kernel, kernel]. <paramref name="pad"/> zeros go before both axes, <paramref name="padEnd"/> after.
    /// <paramref name="columnStride"/> is for a width that moves at another pace than the height.
    /// </summary>
    public static float[] Conv2d(float[] x, int inCh, int height, int width, float[] weight, float[]? bias, int outCh, int kernel, int stride, int pad, int padEnd,
        out int outHeight, out int outWidth, int? columnStride = null)
    {
        int across = columnStride ?? stride, rows = (height + pad + padEnd - kernel) / stride + 1, columns = (width + pad + padEnd - kernel) / across + 1, size = rows * columns;
        (outHeight, outWidth) = (rows, columns);
        var taps = new float[inCh * kernel * kernel * size];
        Parallel.For(0, inCh * kernel * kernel, tap =>
        {
            int channel = tap / (kernel * kernel), down = tap / kernel % kernel - pad, right = tap % kernel - pad;
            for (int row = 0; row < rows; row++)
            {
                int y = row * stride + down;
                if ((uint)y >= (uint)height) continue;
                var from = x.AsSpan((channel * height + y) * width, width);
                var to = taps.AsSpan((tap * rows + row) * columns, columns);
                for (int column = 0, at = right; column < columns; column++, at += across)
                    if ((uint)at < (uint)width) to[column] = from[at];
            }
        });
        return HifiGanKernels.Conv1dPadded(taps, inCh * kernel * kernel, size, weight, bias, outCh, kernel: 1, dilation: 1, pad: 0);
    }

    /// <summary>As <see cref="Conv2d"/> with one filter per channel, weight [channel, kernel, kernel].</summary>
    public static float[] DepthwiseConv2d(float[] x, int channels, int height, int width, float[] weight, float[] bias, int kernel, int stride, int pad,
        int padEnd, out int outHeight, out int outWidth)
    {
        int rows = (height + pad + padEnd - kernel) / stride + 1, columns = (width + pad + padEnd - kernel) / stride + 1;
        (outHeight, outWidth) = (rows, columns);
        var output = new float[channels * rows * columns];
        Parallel.For(0, channels, channel =>
        {
            output.AsSpan(channel * rows * columns, rows * columns).Fill(bias[channel]);
            for (int row = 0; row < rows; row++)
            {
                var to = output.AsSpan((channel * rows + row) * columns, columns);
                for (int tap = 0; tap < kernel * kernel; tap++)
                {
                    int y = row * stride - pad + tap / kernel, right = tap % kernel - pad;
                    if ((uint)y >= (uint)height) continue;
                    var from = x.AsSpan((channel * height + y) * width, width);
                    float factor = weight[channel * kernel * kernel + tap];
                    int first = right < 0 ? (stride - 1 - right) / stride : 0;
                    for (int column = first, at = right + first * stride; column < columns && at < from.Length; column++, at += stride)
                        to[column] += factor * from[at];
                }
            }
        });
        return output;
    }
}
