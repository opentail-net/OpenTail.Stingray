using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class ConformerKernelsTests
{
    private readonly Random _random = new(9);

    private float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => _random.NextSingle() * 2 - 1)];

    private float[][] Rows(int rows, int columns) => [.. Enumerable.Range(0, rows).Select(_ => Values(columns))];

    [Theory]
    [InlineData(37, false)]
    [InlineData(37, true)] // each query sees its own block of four and the block before it
    [InlineData(1, false)]
    public void RelPosAttention_matches_the_definition(int t, bool window)
    {
        const int heads = 3, headDim = 20, dim = heads * headDim;
        float[][] q = Rows(t, dim), k = Rows(t, dim), v = Rows(t, dim), r = Rows(2 * t - 1, dim);
        float[] biasU = Values(dim), biasV = Values(dim);
        (int From, int To) Keys(int i) => window ? (Math.Max(0, i / 4 - 1) * 4, Math.Min(t, (i / 4 + 1) * 4)) : (0, t);
        var actual = ConformerKernels.RelPosAttention(q, k, v, r, biasU, biasV, heads, headDim, window ? Keys : null);

        for (int i = 0; i < t; i++)
            for (int h = 0; h < heads; h++)
            {
                var (from, to) = Keys(i);
                var weights = new double[t];
                for (int j = from; j < to; j++)
                {
                    double score = 0;
                    for (int d = h * headDim; d < (h + 1) * headDim; d++)
                        score += ((double)q[i][d] + biasU[d]) * k[j][d] + ((double)q[i][d] + biasV[d]) * r[t - 1 - i + j][d];
                    weights[j] = Math.Exp(score / Math.Sqrt(headDim));
                }
                double sum = weights.Sum();
                for (int d = h * headDim; d < (h + 1) * headDim; d++)
                    Assert.Equal(Enumerable.Range(from, to - from).Sum(j => weights[j] / sum * v[j][d]), actual[i][d], 1e-5);
            }
    }

    [Fact]
    public void Conv2d_can_move_slower_across_than_down() // CAM++: only the bands get fewer
    {
        const int inCh = 2, outCh = 3, height = 9, width = 7, kernel = 3;
        float[] x = Values(inCh * height * width), weight = Values(outCh * inCh * kernel * kernel);
        float[] every = ConformerKernels.Conv2d(x, inCh, height, width, weight, null, outCh, kernel, 1, 1, 1, out _, out _);
        float[] actual = ConformerKernels.Conv2d(x, inCh, height, width, weight, null, outCh, kernel, 2, 1, 1, out int rows, out int columns, columnStride: 1);
        Assert.Equal((5, 7), (rows, columns));
        for (int o = 0; o < outCh; o++)
            for (int row = 0; row < rows; row++)
                for (int column = 0; column < columns; column++) Assert.Equal(every[(o * height + 2 * row) * width + column], actual[(o * rows + row) * columns + column], 1e-5);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 1)] // Nemotron: more padding before than after
    public void Conv2d_matches_the_definition(int pad, int padEnd)
    {
        const int inCh = 2, outCh = 3, height = 11, width = 8, kernel = 3, stride = 2;
        float[] x = Values(inCh * height * width), weight = Values(outCh * inCh * kernel * kernel), bias = Values(outCh);
        var actual = ConformerKernels.Conv2d(x, inCh, height, width, weight, bias, outCh, kernel, stride, pad, padEnd, out int rows, out int columns);
        var depthwise = ConformerKernels.DepthwiseConv2d(x, inCh, height, width, weight, bias, kernel, stride, pad, padEnd, out int depthRows, out int depthColumns);

        Assert.Equal(((height + pad + padEnd - kernel) / stride + 1, (width + pad + padEnd - kernel) / stride + 1), (rows, columns));
        Assert.Equal((rows, columns), (depthRows, depthColumns));
        double Sum(int channel, int weightOffset, int row, int column)
        {
            double sum = 0;
            for (int down = 0; down < kernel; down++)
                for (int right = 0; right < kernel; right++)
                {
                    int y = row * stride - pad + down, at = column * stride - pad + right;
                    if ((uint)y < height && (uint)at < width) sum += (double)x[(channel * height + y) * width + at] * weight[weightOffset + down * kernel + right];
                }
            return sum;
        }
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
            {
                for (int o = 0; o < outCh; o++)
                    Assert.Equal(bias[o] + Enumerable.Range(0, inCh).Sum(i => Sum(i, (o * inCh + i) * kernel * kernel, row, column)), actual[(o * rows + row) * columns + column], 1e-5);
                for (int i = 0; i < inCh; i++)
                    Assert.Equal(bias[i] + Sum(i, i * kernel * kernel, row, column), depthwise[(i * rows + row) * columns + column], 1e-5);
            }
    }

    [Theory]
    [InlineData(4)] // both sides
    [InlineData(8)] // causal
    public void DepthwiseRows_matches_the_definition(int pad)
    {
        const int t = 15, dim = 10, kernel = 9;
        var x = Rows(t, dim);
        float[] weight = Values(dim * kernel), bias = Values(dim);
        var actual = ConformerKernels.DepthwiseRows(x, weight, bias, kernel, pad);
        for (int i = 0; i < t; i++)
            for (int d = 0; d < dim; d++)
            {
                double expected = bias[d];
                for (int tap = 0; tap < kernel; tap++)
                    if ((uint)(i - pad + tap) < t) expected += (double)weight[d * kernel + tap] * x[i - pad + tap][d];
                Assert.Equal(expected, actual[i][d], 1e-5);
            }

        var flat = new float[t * dim];
        ConformerKernels.DepthwiseRows([.. x.SelectMany(row => row)], flat, t, weight, bias, kernel, pad);
        Assert.Equal(actual.SelectMany(row => row), flat);
    }

    [Fact]
    public void Glu_OverOneArray_IsTheJaggedOne()
    {
        const int t = 7, dim = 10;
        var x = Rows(t, 2 * dim);
        var flat = new float[t * dim];
        ConformerKernels.Glu([.. x.SelectMany(row => row)], flat, t, dim);
        Assert.Equal(ConformerKernels.Glu(x).SelectMany(row => row), flat);
        Assert.Equal(x[2][3] / (1 + Math.Exp(-x[2][dim + 3])), flat[2 * dim + 3], 1e-6);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FoldBatchNorm_GivesWhatTheConvolutionAndTheNormGive(bool withBias)
    {
        const int t = 15, dim = 10, kernel = 9;
        var x = Rows(t, dim);
        float[] weight = Values(dim * kernel), factor = Values(dim), shift = Values(dim), mean = Values(dim), variance = [.. Values(dim).Select(v => v * v + 0.1f)];
        float[]? bias = withBias ? Values(dim) : null;
        var (folded, foldedBias) = ConformerKernels.FoldBatchNorm(weight, bias, factor, shift, mean, variance, eps: 1e-3f);
        var apart = ConformerKernels.DepthwiseRows(x, weight, bias, kernel, 4);
        var together = ConformerKernels.DepthwiseRows(x, folded, foldedBias, kernel, 4);
        for (int i = 0; i < t; i++)
            for (int d = 0; d < dim; d++)
                Assert.Equal((apart[i][d] - mean[d]) / Math.Sqrt(variance[d] + 1e-3) * factor[d] + shift[d], together[i][d], 2e-5);
    }

    /// <summary>The front end's three steps, against the same steps made one by one, with the frames first in the result.</summary>
    [Theory]
    [InlineData(37, 1, 1)] // Parakeet and Cohere Transcribe
    [InlineData(40, 2, 1)] // Nemotron
    public void Subsample_IsItsThreeSteps(int frames, int pad, int padEnd)
    {
        const int bands = 24, channels = 6;
        float[] mel = Values(frames * bands), first = Values(channels * 9), a = Values(channels * 9), mixA = Values(channels * channels), b = Values(channels * 9), mixB = Values(channels * channels);
        float[][] biases = Rows(5, channels);
        var rows = ConformerKernels.Subsample(mel, frames, bands, new(first, biases[0], a, biases[1], mixA, biases[2], b, biases[3], mixB, biases[4]), HifiGanKernels.ReluInPlace, pad, padEnd, out int outFrames);

        var x = ConformerKernels.Conv2d(mel, 1, frames, bands, first, biases[0], channels, 3, 2, pad, padEnd, out int height, out int width);
        HifiGanKernels.ReluInPlace(x);
        foreach (var (filters, filtersBias, mix, mixBias) in new[] { (a, biases[1], mixA, biases[2]), (b, biases[3], mixB, biases[4]) })
        {
            x = ConformerKernels.DepthwiseConv2d(x, channels, height, width, filters, filtersBias, 3, 2, pad, padEnd, out height, out width);
            x = ConformerKernels.Conv2d(x, channels, height, width, mix, mixBias, channels, 1, 1, 0, 0, out height, out width);
            HifiGanKernels.ReluInPlace(x);
        }
        Assert.Equal(height, outFrames);
        for (int t = 0; t < height; t++)
            for (int c = 0; c < channels; c++)
                for (int f = 0; f < width; f++) Assert.Equal(x[(c * height + t) * width + f], rows[(t * channels + c) * width + f], 1e-4f);
    }
}
