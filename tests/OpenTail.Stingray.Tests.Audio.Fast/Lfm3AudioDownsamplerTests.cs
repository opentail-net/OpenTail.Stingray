using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3AudioDownsamplerTests
{
    [Fact]
    public void StrideTwo_UsesCenteredKernelAndRightPadding()
    {
        int time = 3, freq = 3;
        float[] input = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        float[] kernel = Enumerable.Repeat(1f, 9).ToArray();
        float[] output = Lfm3AudioDownsampler.ConvStride2(input, ref time, ref freq, 1, 1, kernel, [0], false);
        Assert.Equal(2, time);
        Assert.Equal(2, freq);
        float[] sums = [12, 16, 24, 28];
        for (int i = 0; i < sums.Length; i++)
            Assert.InRange(Math.Abs(output[i] - sums[i] / (1 + MathF.Exp(-sums[i]))), 0, 0.00001f);
    }

    [Fact]
    public void StrideTwo_GgufTimeIsTheContiguousKernelAxis()
    {
        int time = 3, freq = 3;
        float[] kernel = new float[9];
        kernel[7] = 1;
        float[] output = Lfm3AudioDownsampler.ConvStride2([1, 2, 3, 4, 5, 6, 7, 8, 9],
            ref time, ref freq, 1, 1, kernel, [0], false);
        Assert.InRange(Math.Abs(output[0] - 2 / (1 + MathF.Exp(-2))), 0, 0.00001f);
        Assert.InRange(Math.Abs(output[2] - 8 / (1 + MathF.Exp(-8))), 0, 0.00001f);
    }

    [Fact]
    public void RealProjector_DownsamplesMelToFiniteRows()
    {
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        using var sampler = Lfm3AudioDownsampler.Open(path!);
        float[] pcm = Enumerable.Range(0, 721).Select(i => ((i * 17 % 101) - 50) / 100f).ToArray();
        float[] mel = new Lfm3MelExtractor().Extract(pcm, out int frames);
        float[] output = sampler.Forward(mel, frames, out int rows);
        Assert.Equal(1, rows);
        Assert.Equal(768, output.Length);
        Assert.All(output, x => Assert.True(float.IsFinite(x)));
        Assert.Contains(output, x => x != 0);
    }

    [Fact]
    public void RealProjector_MatchesIndependentNumpyConvolutions()
    {
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        using var sampler = Lfm3AudioDownsampler.Open(path!);
        float[] mel = Enumerable.Range(0, 128 * 4).Select(i => ((i * 17 % 101) - 50) / 100f).ToArray();
        float[] output = sampler.Forward(mel, 4, out int rows);
        Assert.Equal(1, rows);
        // NumPy cross-correlation, SiLU, channel-major flatten and dequantized Q8 projection.
        (int Index, float Value)[] reference =
        [
            (0, -0.024076f), (1, -0.261715f), (2, 0.006748f), (3, -0.013820f),
            (7, -0.008120f), (15, 0.021210f), (31, -0.001112f), (63, 0.013903f),
            (127, 0.015937f), (255, 0.018424f), (511, -0.014631f), (767, 0.001422f),
        ];
        foreach (var e in reference)
            Assert.InRange(Math.Abs(output[e.Index] - e.Value), 0, 0.003f);
    }
}
