using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The CPU convolution against the definition, over the shapes that pick its different paths. No weights.</summary>
public sealed class Conv2DTests
{
    [Theory]
    [InlineData(1, 5, 20, 13, 17, 3, 3, 1, 1)]   // blocks, a partly filled weight panel, not square
    [InlineData(2, 6, 16, 11, 9, 3, 3, 1, 1)]    // two pictures
    [InlineData(1, 4, 24, 20, 22, 3, 3, 2, 1)]   // stride 2
    [InlineData(1, 4, 24, 21, 19, 3, 3, 2, 0)]   // stride 2 without padding
    [InlineData(1, 3, 9, 16, 16, 5, 5, 1, 2)]
    [InlineData(1, 3, 16, 12, 12, 7, 7, 1, 3)]   // several rows and columns outside the picture
    [InlineData(1, 4, 17, 30, 3, 3, 5, 1, 2)]    // wider than high, a picture narrower than the kernel
    [InlineData(1, 8, 3, 16, 16, 3, 3, 1, 1)]    // few output channels
    [InlineData(1, 8, 32, 4, 4, 3, 3, 1, 1)]     // tiny picture
    [InlineData(1, 16, 80, 12, 12, 1, 1, 1, 0)]
    public void MatchesTheDefinition(int n, int inC, int outC, int h, int w, int kH, int kW, int stride, int padding)
    {
        var random = new Random(3);
        float[] Fill(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() - 0.5f)];
        float[] x = Fill(n * inC * h * w), k = Fill(outC * inC * kH * kW), b = Fill(outC);
        int outH = (h + 2 * padding - kH) / stride + 1, outW = (w + 2 * padding - kW) / stride + 1;
        foreach (float[]? bias in new[] { b, null })
        {
            float[] y = DiffusionOps.Conv2D(x, k, bias, n, inC, h, w, outC, kH, kW, stride, padding);
            Assert.Equal(n * outC * outH * outW, y.Length);
            for (int i = 0; i < y.Length; i++)
            {
                int picture = i / (outC * outH * outW), oc = i / (outH * outW) % outC, oy = i / outW % outH, ox = i % outW;
                double sum = bias?[oc] ?? 0;
                for (int ic = 0; ic < inC; ic++)
                    for (int ky = 0; ky < kH; ky++)
                        for (int kx = 0; kx < kW; kx++)
                        {
                            int sy = oy * stride - padding + ky, sx = ox * stride - padding + kx;
                            if (sy >= 0 && sy < h && sx >= 0 && sx < w)
                                sum += (double)x[((picture * inC + ic) * h + sy) * w + sx] * k[((oc * inC + ic) * kH + ky) * kW + kx];
                        }
                Assert.True(Math.Abs(sum - y[i]) < 1e-4, $"output {i}: {y[i]} instead of {sum}");
            }
        }
    }
}
