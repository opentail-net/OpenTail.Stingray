using OpenTail.Stingray.Audio.VibeVoice;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The block of the VibeVoice sound encoders and decoder against plain loops, and the length that the causal convolution gives.</summary>
public sealed class VibeVoiceConvNeXtBlockTests
{
    [Theory]
    [InlineData(12, 700, 5)] // narrow, cut into runs, and a width that does not fill the registers
    [InlineData(32, 90, 1)]
    [InlineData(256, 130, 64)]
    [InlineData(520, 9, 2)] // wide
    public void Stage_IsThePlainArithmetic_InOnePieceAndInMany(int channels, int frames, int piece)
    {
        const float eps = 1e-5f;
        var rng = new Random(42);
        float[][] input = MakeRandom(channels, frames, rng);
        VibeVoiceConvNeXtBlockWeights[] blocks = [Block(channels, rng), Block(channels, rng)];
        float[][] expected = blocks.Aggregate(input, (x, block) => Plain(x, block, eps));

        Near(expected, VibeVoiceConvNeXtBlock.Stage(input, blocks, eps));

        var state = VibeVoiceTokenizerStreamingState.ForEncoder(new VibeVoiceTokenizerEncoderWeights { DownsampleWeights = [], DownsampleBiases = [], DownsampleStrides = [], Stages = [blocks], HeadWeight = [], HeadBias = [] });
        var parts = new List<float[][]>();
        for (int t = 0; t < frames; t += piece)
        {
            state.BeginChunk();
            parts.Add(VibeVoiceConvNeXtBlock.Stage([.. input.Select(row => row[t..Math.Min(frames, t + piece)])], blocks, eps, state));
        }
        Near(expected, [.. Enumerable.Range(0, channels).Select(c => parts.SelectMany(part => part[c]).ToArray())]);
    }

    private static VibeVoiceConvNeXtBlockWeights Block(int channels, Random rng) => new()
    {
        NormWeight = MakeRandomFlat(channels, rng),
        MixerWeight = MakeRandom(channels, 7, rng),
        MixerBias = MakeRandomFlat(channels, rng),
        Gamma = MakeRandomFlat(channels, rng, 1),
        FfnNormWeight = MakeRandomFlat(channels, rng, 1),
        FfnLinear1Weight = new(MakeRandomFlat(4 * channels * channels, rng), null, 4 * channels, channels),
        FfnLinear1Bias = MakeRandomFlat(4 * channels, rng),
        FfnLinear2Weight = new(MakeRandomFlat(4 * channels * channels, rng), null, channels, 4 * channels),
        FfnLinear2Bias = MakeRandomFlat(channels, rng),
        FfnGamma = MakeRandomFlat(channels, rng, 1),
    };

    private static float[][] Plain(float[][] x, VibeVoiceConvNeXtBlockWeights w, float eps)
    {
        int channels = x.Length, frames = x[0].Length;
        float[][] normed = Norm(x, w.NormWeight);
        x = [.. x.Select((row, c) => row.Select((v, t) => v + w.Gamma[c] * (w.MixerBias![c] + Enumerable.Range(0, 7).Sum(k => t + k < 6 ? 0 : w.MixerWeight[c][k] * normed[c][t + k - 6]))).ToArray())];
        float[][] again = Norm(x, w.FfnNormWeight);
        var flat = new float[frames * channels];
        for (int t = 0; t < frames; t++) for (int c = 0; c < channels; c++) flat[t * channels + c] = again[c][t];
        var h = new float[frames * 4 * channels];
        w.FfnLinear1Weight.Forward(flat, h, frames);
        for (int i = 0; i < h.Length; i++) h[i] = OpenTail.Stingray.Cpu.ErfGelu.Apply(h[i] + w.FfnLinear1Bias![i % (4 * channels)]);
        w.FfnLinear2Weight.Forward(h, flat, frames);
        return [.. x.Select((row, c) => row.Select((v, t) => v + w.FfnGamma[c] * (flat[t * channels + c] + w.FfnLinear2Bias![c])).ToArray())];

        float[][] Norm(float[][] of, float[] weight)
        {
            var size = Enumerable.Range(0, frames).Select(t => MathF.Sqrt(of.Sum(row => row[t] * row[t]) / channels + eps)).ToArray();
            return [.. of.Select((row, c) => row.Select((v, t) => v / size[t] * weight[c]).ToArray())];
        }
    }

    private static void Near(float[][] expected, float[][] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int c = 0; c < expected.Length; c++)
        {
            Assert.Equal(expected[c].Length, actual[c].Length);
            for (int t = 0; t < expected[c].Length; t++) Assert.Equal(expected[c][t], actual[c][t], 2e-5f);
        }
    }

    [Theory]
    [InlineData(37, 7, 1)]
    [InlineData(100, 3, 2)]
    [InlineData(64, 5, 4)]
    [InlineData(13, 11, 1)]
    public void CausalConv1d_ProducesExpectedFrameCountForVariousShapes(int frames, int kernel, int stride)
    {
        const int inCh = 4, outCh = 6;
        var rng = new Random(7);
        var input = MakeRandom(inCh, frames, rng);
        var weight = new float[outCh][][];
        for (int oc = 0; oc < outCh; oc++)
        {
            weight[oc] = new float[inCh][];
            for (int ic = 0; ic < inCh; ic++) weight[oc][ic] = MakeRandomFlat(kernel, rng);
        }

        var (output, outFrames) = VibeVoiceConvNeXtBlock.CausalConv1d(input, weight, null, stride);

        // Real Encodec/DAC-style causal conv should produce ceil(frames/stride) output frames.
        int expected = (int)Math.Ceiling((double)frames / stride);
        Assert.Equal(expected, outFrames);
        Assert.Equal(outCh, output.Length);
        foreach (var row in output)
        {
            Assert.Equal(outFrames, row.Length);
            foreach (var v in row) Assert.True(float.IsFinite(v));
        }
    }

    private static float[][] MakeRandom(int dim0, int dim1, Random rng)
    {
        var output = new float[dim0][];
        for (int i = 0; i < dim0; i++) output[i] = MakeRandomFlat(dim1, rng);
        return output;
    }

    private static float[] MakeRandomFlat(int count, Random rng, float size = 0.1f)
    {
        var output = new float[count];
        for (int i = 0; i < count; i++) output[i] = (float)(rng.NextDouble() * 2 - 1) * size;
        return output;
    }
}
