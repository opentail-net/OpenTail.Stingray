using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine.Verification;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3WaveformDecoderTests
{
    [Fact]
    public void StreamingIstft_MatchesIndependentDcOverlapAndCenteredTrim()
    {
        const int size = 8, hop = 2, frames = 5, trim = 3;
        var decoder = new Lfm3StreamingIstft(size, hop);
        float[] polar = new float[2 * (size / 2 + 1)];
        for (int i = 1; i <= size / 2; i++) polar[i] = -100;
        var actual = new List<float>();
        for (int i = 0; i < frames; i++) actual.AddRange(decoder.ProcessFrame(polar));
        actual.AddRange(decoder.Finish());

        int length = (frames - 1) * hop + size;
        var sum = new double[length];
        var weight = new double[length];
        for (int frame = 0; frame < frames; frame++)
        for (int i = 0; i < size; i++)
        {
            double window = 0.5 * (1 - Math.Cos(2 * Math.PI * i / size));
            sum[frame * hop + i] += window / size;
            weight[frame * hop + i] += window * window;
        }
        Assert.Equal(length - 2 * trim, actual.Count);
        for (int i = 0; i < actual.Count; i++)
        {
            int p = i + trim;
            double expected = weight[p] > 1e-8 ? sum[p] / weight[p] : sum[p];
            Assert.InRange(Math.Abs(actual[i] - expected), 0, 1e-6);
        }
        Assert.Throws<InvalidOperationException>(() => decoder.Finish());
        Assert.Throws<InvalidOperationException>(() => decoder.ProcessFrame(polar));
    }

    [Fact]
    public void StreamingIstft_RejectsInvalidFramesAndHandlesEmptyStream()
    {
        var decoder = new Lfm3StreamingIstft(8, 2);
        Assert.Throws<ArgumentException>(() => decoder.ProcessFrame([0]));
        Assert.Empty(decoder.Finish());
    }

    [Fact]
    public void RealProjector_ValidatesCodecBoundaryBeforeDecoding()
    {
        string? path = ModelLocator.FindDeep("mmproj-LFM3-Omni-2B-Q8_0.gguf");
        Assert.SkipUnless(path is not null, "LFM3 Q8 projector required.");
        using var decoder = Lfm3WaveformDecoder.Open(path!);
        Assert.Throws<ArgumentException>(() => decoder.Push([0]));
        int[] codes = new int[12];
        codes[5] = 2016;
        Assert.Throws<ArgumentOutOfRangeException>(() => decoder.Push(codes));
        codes[5] = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => decoder.Push(codes));
        Assert.Empty(decoder.Finish());
        Assert.Throws<InvalidOperationException>(() => decoder.Push(new int[12]));
    }
}
