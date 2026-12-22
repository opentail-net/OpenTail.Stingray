using OpenTail.Stingray.Audio.Parakeet;

namespace OpenTail.Stingray.Tests.Audio;

/// <summary>The rule that cuts a long recording into pieces for Parakeet; no model needed.</summary>
public sealed class ParakeetSplitterTests
{
    private const int Rate = 16000;
    private const int Max = ParakeetSplitter.MaxPieceSamples;

    private static float[] Noise(int samples, int seed = 1)
    {
        var random = new Random(seed);
        var pcm = new float[samples];
        for (int i = 0; i < samples; i++) pcm[i] = (float)(random.NextDouble() - 0.5);
        return pcm;
    }

    private static void AssertCoversOnce(List<(int Start, int Length)> pieces, int samples)
    {
        int next = 0;
        foreach (var (start, length) in pieces)
        {
            Assert.Equal(next, start);
            Assert.InRange(length, 0, Max);
            next = start + length;
        }
        Assert.Equal(samples, next);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(Max - 1)]
    [InlineData(Max)]
    public void UpToTheLimit_OnePiece(int samples)
    {
        var pieces = ParakeetSplitter.Split(Noise(samples));
        Assert.Equal((0, samples), Assert.Single(pieces));
    }

    [Theory]
    [InlineData(Max + 1)]
    [InlineData(Max + Rate)]
    [InlineData(2 * Max)]
    [InlineData(2 * Max + 7)]
    [InlineData(20 * 60 * Rate + 123)]
    public void LongRecording_EverySampleOnce_NoPieceOverTheLimit(int samples)
    {
        var pieces = ParakeetSplitter.Split(Noise(samples));
        Assert.True(pieces.Count > 1);
        AssertCoversOnce(pieces, samples);
    }

    [Fact]
    public void CutsInTheQuietPlace()
    {
        var pcm = Noise(45 * Rate);
        int quietFrom = 23 * Rate, quietLength = Rate / 2;
        Array.Clear(pcm, quietFrom, quietLength);

        var pieces = ParakeetSplitter.Split(pcm);

        AssertCoversOnce(pieces, pcm.Length);
        Assert.InRange(pieces[1].Start, quietFrom, quietFrom + quietLength);
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(0.3f)]
    public void NoQuietPlace_StillCuts_AtTheLimit(float level)
    {
        var pcm = new float[70 * Rate];
        Array.Fill(pcm, level);

        var pieces = ParakeetSplitter.Split(pcm);

        AssertCoversOnce(pieces, pcm.Length);
        Assert.Equal([(0, Max), (Max, Max), (2 * Max, 10 * Rate)], pieces);
    }

    [Fact]
    public void AShortTail_IsNotLeftAsItsOwnPiece()
    {
        var pcm = Noise(Max + Rate / 2);
        // The quietest place is near the end, where cutting would leave half a second or less.
        Array.Clear(pcm, Max - Rate / 4, Rate / 2);

        var pieces = ParakeetSplitter.Split(pcm);

        AssertCoversOnce(pieces, pcm.Length);
        Assert.Equal(2, pieces.Count);
        Assert.True(pieces[1].Length >= ParakeetSplitter.MinTailSeconds * Rate);
    }
}
