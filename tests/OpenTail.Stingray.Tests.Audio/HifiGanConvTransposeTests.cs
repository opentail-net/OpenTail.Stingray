using OpenTail.Stingray.Audio.Primitives;

namespace OpenTail.Stingray.Tests.Audio;

public sealed class HifiGanConvTransposeTests
{
    [Theory]
    [InlineData(512, 256, 16, 8, 100, 4, 0)]  // a vocoder's first stage
    [InlineData(32, 16, 4, 2, 5000, 1, 0)]    // and its last
    [InlineData(16, 3, 7, 3, 65, 2, 1)]       // odd sizes, output padding
    [InlineData(17, 5, 5, 5, 8, 0, 0)]        // no overlap
    [InlineData(8, 4, 8, 4, 50, 2, 0)]        // few channels: the plain loop
    [InlineData(20, 4, 8, 4, 3, 2, 0)]        // few times: the plain loop
    public void Matches_the_definition(int inCh, int outCh, int kernel, int stride, int t, int padding, int outputPadding)
    {
        int outT = (t - 1) * stride - 2 * padding + kernel + outputPadding;
        var (x, weight, bias) = Values(inCh, outCh, kernel, t);
        Check(HifiGanKernels.ConvTranspose1dCropped(x, inCh, t, weight, bias, outCh, kernel, stride, padding, outputPadding), padding, outT);
        // The causal form keeps the first t * stride samples.
        Check(HifiGanKernels.ConvTranspose1dWindow(x, inCh, t, weight, bias, outCh, kernel, stride, 0, t * stride), 0, t * stride);

        void Check(float[] actual, int skip, int length)
        {
            var expected = new double[outCh * length];
            for (int oc = 0; oc < outCh; oc++)
            {
                for (int i = 0; i < length; i++) expected[oc * length + i] = bias[oc];
                for (int ic = 0; ic < inCh; ic++)
                    for (int ti = 0; ti < t; ti++)
                        for (int k = 0; k < kernel; k++)
                            if ((uint)(ti * stride + k - skip) < (uint)length)
                                expected[oc * length + ti * stride + k - skip] += (double)x[ic * t + ti] * weight[(ic * outCh + oc) * kernel + k];
            }
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-4);
        }
    }

    [Theory]
    [InlineData(3, 9000, 7, 1, 6)]  // causal, more than one block
    [InlineData(3, 9000, 7, 9, 27)] // same padding, dilated
    [InlineData(2, 5, 7, 3, 9)]     // shorter than the filter
    public void Depthwise_matches_the_definition(int channels, int t, int kernel, int dilation, int pad)
    {
        var (x, weight, bias) = Values(channels, 1, kernel, t);
        bias = [.. Enumerable.Range(0, channels).Select(c => bias[0] + c)];
        var actual = new float[channels * t];
        HifiGanKernels.DepthwiseConv1dPadded(x, channels, t, weight, bias, kernel, dilation, pad, actual);
        for (int c = 0; c < channels; c++)
            for (int ti = 0; ti < t; ti++)
            {
                double expected = bias[c];
                for (int k = 0; k < kernel; k++)
                    if ((uint)(ti + k * dilation - pad) < (uint)t) expected += (double)x[c * t + ti + k * dilation - pad] * weight[c * kernel + k];
                Assert.Equal(expected, actual[c * t + ti], 1e-5);
            }
    }

    [Theory]
    [InlineData(6, 10, 4, 2, 200, 1, 2)]   // causal, halves the rate
    [InlineData(5, 3, 10, 5, 503, 1, 5)]   // odd stride, a length that is no multiple of it
    [InlineData(4, 7, 3, 1, 70, 3, 6)]     // dilated, every time
    public void Strided_matches_the_definition(int inCh, int outCh, int kernel, int stride, int t, int dilation, int pad)
    {
        var (x, weight, bias) = Values(inCh, outCh, kernel, t);
        int outT = (t + pad - (kernel - 1) * dilation - 1) / stride + 1;
        float[] actual = HifiGanKernels.Conv1dStrided(x, inCh, t, weight, bias, outCh, kernel, stride, dilation, pad, outT);
        Assert.Equal(outCh * outT, actual.Length);
        for (int oc = 0; oc < outCh; oc++)
            for (int ti = 0; ti < outT; ti++)
            {
                double expected = bias[oc];
                for (int ic = 0; ic < inCh; ic++)
                    for (int k = 0; k < kernel; k++)
                        if ((uint)(ti * stride + k * dilation - pad) < (uint)t) expected += (double)x[ic * t + ti * stride + k * dilation - pad] * weight[(oc * inCh + ic) * kernel + k];
                Assert.Equal(expected, actual[oc * outT + ti], 1e-5);
            }
    }

    private static (float[] X, float[] Weight, float[] Bias) Values(int inCh, int outCh, int kernel, int t)
    {
        var random = new Random(5);
        float[] Fill(int count, float size) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * size)];
        return (Fill(inCh * t, 1), Fill(inCh * outCh * kernel, 0.2f), Fill(outCh, 0.1f));
    }
}
