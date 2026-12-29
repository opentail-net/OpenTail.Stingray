using OpenTail.Stingray.Audio.Lfm3;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3MelFeatureStreamTests
{
    [Theory]
    [InlineData(1, 1)]
    [InlineData(159, 17)]
    [InlineData(399, 31)]
    [InlineData(400, 400)]
    [InlineData(401, 1)]
    [InlineData(559, 160)]
    [InlineData(560, 37)]
    [InlineData(561, 560)]
    [InlineData(1280, 160)]
    [InlineData(5281, 123)]
    [InlineData(16401, 1600)]
    public void ArbitraryPcmChunks_MatchWholeClip(int length, int maxChunk)
    {
        var random = new Random(1234);
        float[] pcm = Enumerable.Range(0, length).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        float[] whole = new Lfm3MelExtractor().Extract(pcm, out int total);
        var stream = new Lfm3MelFeatureStream();
        var parts = new List<(float[] Mel, int Frames)>();
        for (int offset = 0; offset < length;)
        {
            int count = Math.Min(random.Next(1, maxChunk + 1), length - offset);
            float[] mel = stream.Push(pcm.AsSpan(offset, count), out int frames);
            parts.Add((mel, frames));
            offset += count;
            int complete = offset < 400 ? 0 : 1 + (offset - 400) / 160;
            Assert.Equal(complete, stream.FramesEmitted);
        }
        float[] tail = stream.Finish(out int tailFrames);
        parts.Add((tail, tailFrames));
        Assert.Equal(length, stream.SamplesReceived);
        Assert.Equal(total, stream.FramesEmitted);
        Assert.Equal(total, parts.Sum(p => p.Frames));
        int start = 0;
        foreach (var (mel, frames) in parts)
        {
            Assert.Equal(128 * frames, mel.Length);
            for (int bin = 0; bin < 128; bin++)
                Assert.Equal(whole.AsSpan(bin * total + start, frames).ToArray(), mel.AsSpan(bin * frames, frames).ToArray());
            start += frames;
        }
        Assert.Throws<InvalidOperationException>(() => stream.Push([], out _));
        Assert.Throws<InvalidOperationException>(() => stream.Finish(out _));
    }

    [Fact]
    public void EmptyStream_EmitsNothingAndFinishesOnce()
    {
        var stream = new Lfm3MelFeatureStream();
        Assert.Empty(stream.Push([], out int pushed));
        Assert.Equal(0, pushed);
        Assert.Empty(stream.Finish(out int finished));
        Assert.Equal(0, finished);
        Assert.Equal(0, stream.FramesEmitted);
        Assert.Throws<InvalidOperationException>(() => stream.Finish(out _));
    }
}
