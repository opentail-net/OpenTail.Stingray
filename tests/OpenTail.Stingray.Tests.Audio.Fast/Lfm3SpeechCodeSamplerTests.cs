using OpenTail.Stingray.Audio.Lfm3;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3SpeechCodeSamplerTests
{
    [Fact]
    public void Reveal_UsesThreePassesAndCurrentCodes()
    {
        int[] order = Enumerable.Range(0, 12).Reverse().ToArray();
        var seen = new List<int[]>();
        float[] Predict(int[] codes)
        {
            seen.Add((int[])codes.Clone());
            var logits = new float[12 * Lfm3SpeechDepthformer.Vocabulary];
            for (int i = 0; i < 12; i++) logits[i * Lfm3SpeechDepthformer.Vocabulary + i] = 10;
            return logits;
        }
        var frame = Lfm3SpeechCodeSampler.SampleFrame(Predict, [], new Random(1), temperature: 0, revealOrder: order);
        Assert.False(frame.IsEnd);
        Assert.Equal(Enumerable.Range(0, 12), frame.Codes);
        Assert.Equal(3, seen.Count);
        Assert.All(seen[0], x => Assert.Equal(-1, x));
        Assert.Equal(4, seen[1].Count(x => x >= 0));
        Assert.Equal(8, seen[2].Count(x => x >= 0));
        Assert.Equal(11, seen[1][11]);
        Assert.Equal(-1, seen[1][0]);
    }

    [Fact]
    public void EndCode_InAnyBookEndsTheWholeFrame()
    {
        float[] Predict(int[] _)
        {
            var logits = new float[12 * Lfm3SpeechDepthformer.Vocabulary];
            logits[Lfm3SpeechDepthformer.EndCode] = 2;
            return logits;
        }
        var frame = Lfm3SpeechCodeSampler.SampleFrame(Predict, [], new Random(2), temperature: 0);
        Assert.True(frame.IsEnd);
        Assert.All(frame.Codes, x => Assert.Equal(Lfm3SpeechDepthformer.EndCode, x));
    }

    [Fact]
    public void Repetition_UsesEachCodeOnceWithinItsOwnBookAndWindow()
    {
        int[] a = new int[12], b = new int[12], c = new int[12];
        a[2] = 3;
        b[2] = 1;
        c[2] = 1;
        float[] logits = [0, 4, -2, 8];
        Lfm3SpeechCodeSampler.ApplyRepetition(logits, 2, [a, b, c], 2, 2);
        Assert.Equal(new float[] { 0, 2, -2, 8 }, logits);
        logits = [0, -4, 0, 0];
        Lfm3SpeechCodeSampler.ApplyRepetition(logits, 2, [b, c], 2, 64);
        Assert.Equal(-8, logits[1]);
    }

    [Fact]
    public void Sampling_RespectsGreedyTopKAndSeed()
    {
        float[] logits = [-3, 1, 2, 0];
        Assert.Equal(2, Lfm3SpeechCodeSampler.Sample(logits, new Random(1), 0, 0));
        var a = new Random(42);
        var b = new Random(42);
        for (int i = 0; i < 20; i++)
        {
            int sample = Lfm3SpeechCodeSampler.Sample(logits, a, 0.4f, 2);
            Assert.Contains(sample, new[] { 1, 2 });
            Assert.Equal(sample, Lfm3SpeechCodeSampler.Sample(logits, b, 0.4f, 2));
        }
    }

    [Fact]
    public void InvalidOrderAndLogitShape_AreRejected()
    {
        Assert.Throws<ArgumentException>(() => Lfm3SpeechCodeSampler.SampleFrame(
            _ => [], [], new Random(1), revealOrder: new int[12]));
        Assert.Throws<InvalidDataException>(() => Lfm3SpeechCodeSampler.SampleFrame(
            _ => [0], [], new Random(1)));
    }
}
