using OpenTail.Stingray.Audio.Lfm3;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3MelExtractorTests
{
    [Fact]
    public void DeterministicWaveform_MatchesNumpyReference()
    {
        // Independent NumPy rfft, periodic Hann and Slaney area-normalized filters.
        float[] pcm = Enumerable.Range(0, 721).Select(i => ((i * 17 % 101) - 50) / 100f).ToArray();
        float[] mel = new Lfm3MelExtractor().Extract(pcm, out int frames);
        Assert.Equal(4, frames);
        Assert.Equal(128 * frames, mel.Length);
        (int Mel, int Frame, float Value)[] expected =
        [
            (0, 0, -0.52683747f), (1, 1, -0.42286491f), (8, 2, 0.79518890f),
            (20, 3, 0.71687984f), (50, 0, 0.44306684f), (80, 2, 0.95285225f),
            (110, 1, 0.92905045f), (127, 3, 0.87041992f),
        ];
        foreach (var e in expected)
            Assert.InRange(Math.Abs(mel[e.Mel * frames + e.Frame] - e.Value), 0, 0.0003f);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(400, 1)]
    [InlineData(401, 2)]
    [InlineData(560, 2)]
    [InlineData(561, 3)]
    public void Silence_RightPadsWithoutCentering(int samples, int expectedFrames)
    {
        float[] mel = new Lfm3MelExtractor().Extract(new float[samples], out int frames);
        Assert.Equal(expectedFrames, frames);
        Assert.All(mel, value => Assert.Equal(-2f, value));
    }

    [Fact]
    public void EmptyAudio_IsRejected() =>
        Assert.Throws<ArgumentException>(() => new Lfm3MelExtractor().Extract([], out _));
}
