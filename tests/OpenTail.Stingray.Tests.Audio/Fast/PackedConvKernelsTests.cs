using OpenTail.Stingray.Audio.Primitives;
using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio.Fast;

/// <summary><see cref="PackedConvKernels"/> and the streaming codec convolutions against the plain loops they replaced.</summary>
public sealed class PackedConvKernelsTests
{
    private static float[] Row(int n, Random rng) => [.. Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1))];

    private static float[][] Rows(int rows, int n, Random rng) => [.. Enumerable.Range(0, rows).Select(_ => Row(n, rng))];

    private static float[][][] Weight(int a, int b, int kernel, Random rng) => [.. Enumerable.Range(0, a).Select(_ => Rows(b, kernel, rng))];

    private static void Near(float[][] expected, float[][] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int c = 0; c < expected.Length; c++)
        {
            Assert.Equal(expected[c].Length, actual[c].Length);
            for (int t = 0; t < expected[c].Length; t++) Assert.True(MathF.Abs(expected[c][t] - actual[c][t]) < 2e-4f, $"[{c}][{t}] {expected[c][t]} vs {actual[c][t]}");
        }
    }

    [Theory]
    [InlineData(3, 5, 7, 1, 1, 50)]
    [InlineData(1, 32, 7, 1, 1, 3000)]
    [InlineData(20, 17, 4, 2, 1, 1)]
    [InlineData(16, 33, 16, 8, 1, 400)]
    [InlineData(5, 3, 7, 1, 9, 200)]
    [InlineData(64, 1, 3, 1, 1, 9000)]
    public void Conv1d_MatchesLoops(int inCh, int outCh, int kernel, int stride, int dilation, int outFrames)
    {
        var rng = new Random(3);
        var input = Rows(inCh, (outFrames - 1) * stride + (kernel - 1) * dilation + 1, rng);
        var weight = Weight(outCh, inCh, kernel, rng);
        var bias = Row(outCh, rng);
        var expected = new float[outCh][];
        for (int oc = 0; oc < outCh; oc++)
        {
            expected[oc] = new float[outFrames];
            for (int t = 0; t < outFrames; t++)
            {
                double sum = bias[oc];
                for (int ic = 0; ic < inCh; ic++)
                    for (int k = 0; k < kernel; k++) sum += weight[oc][ic][k] * input[ic][t * stride + k * dilation];
                expected[oc][t] = (float)sum;
            }
        }
        Near(expected, PackedConvKernels.Conv1d(input, weight, bias, stride, dilation, outFrames));
    }

    [Theory]
    [InlineData(5, 3, 16, 8, 1, 0)]
    [InlineData(7, 20, 10, 5, 6, 0)]
    [InlineData(40, 9, 4, 2, 5, 3)]
    [InlineData(4, 4, 5, 2, 8, 4)]
    public void ConvTranspose1d_MatchesLoops(int inCh, int outCh, int kernel, int stride, int frames, int firstFrame)
    {
        var rng = new Random(4);
        var input = Rows(inCh, frames, rng);
        var weight = Weight(inCh, outCh, kernel, rng);
        var bias = Row(outCh, rng);
        var expected = new float[outCh][];
        for (int oc = 0; oc < outCh; oc++)
        {
            var full = new double[(frames - 1) * stride + kernel];
            Array.Fill(full, bias[oc]);
            for (int ic = 0; ic < inCh; ic++)
                for (int i = 0; i < frames; i++)
                    for (int k = 0; k < kernel; k++) full[i * stride + k] += weight[ic][oc][k] * input[ic][i];
            expected[oc] = [.. full.Skip(firstFrame * stride).Take((frames - firstFrame) * stride).Select(v => (float)v)];
        }
        Near(expected, PackedConvKernels.ConvTranspose1d(input, weight, bias, stride, firstFrame));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void StreamingConvolutions_ChunkByChunkEqualWholeClip(int chunk)
    {
        const int inCh = 6, outCh = 5, kernel = 7, stride = 4, frames = 24;
        var rng = new Random(5);
        var input = Rows(inCh, frames, rng);
        var up = Weight(inCh, outCh, 2 * stride, rng);
        var conv = Weight(outCh, inCh, kernel, rng);
        var depth = Rows(inCh, kernel, rng);
        var bias = Row(outCh, rng);
        var depthBias = Row(inCh, rng);

        float[][] Whole(Func<float[][], float[][]> run) => run(input);
        float[][] Chunked(Func<float[][], float[][]> run)
        {
            var parts = Enumerable.Range(0, frames / chunk).Select(i => run([.. input.Select(r => r[(i * chunk)..((i + 1) * chunk)])])).ToList();
            return [.. Enumerable.Range(0, parts[0].Length).Select(c => parts.SelectMany(p => p[c]).ToArray())];
        }

        float[][]? a = null, b = null, c = null, d = null, e = null, f = null;
        Near(Whole(x => VibeVoiceConvNeXtBlock.SConv1dStreaming(x, conv, bias, 1, ref a)),
            Chunked(x => VibeVoiceConvNeXtBlock.SConv1dStreaming(x, conv, bias, 1, ref b)));
        Near(Whole(x => VibeVoiceConvNeXtBlock.SConvDepthwise1dStreaming(x, depth, depthBias, 1, ref c)),
            Chunked(x => VibeVoiceConvNeXtBlock.SConvDepthwise1dStreaming(x, depth, depthBias, 1, ref d)));
        Near(Whole(x => VibeVoiceConvNeXtBlock.SConvTranspose1dStreaming(x, up, bias, stride, ref e)),
            Chunked(x => VibeVoiceConvNeXtBlock.SConvTranspose1dStreaming(x, up, bias, stride, ref f)));
    }
}
