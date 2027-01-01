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
    }
}
