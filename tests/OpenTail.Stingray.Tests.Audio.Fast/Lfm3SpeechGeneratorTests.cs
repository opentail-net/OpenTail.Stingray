using OpenTail.Stingray.Audio.Lfm3;

namespace OpenTail.Stingray.Tests.Audio.Fast;

public sealed class Lfm3SpeechGeneratorTests
{
    private static float[] Hidden() => new float[Lfm3SpeechDepthformer.LanguageWidth];

    private static float[] Logits(bool end)
    {
        var logits = new float[Lfm3SpeechDepthformer.Codebooks * Lfm3SpeechDepthformer.Vocabulary];
        for (int book = 0; book < Lfm3SpeechDepthformer.Codebooks; book++)
            logits[book * Lfm3SpeechDepthformer.Vocabulary + (end ? Lfm3SpeechDepthformer.EndCode : 7)] = 1000;
        return logits;
    }

    [Fact]
    public void EndOfSpeech_FlushesOnceWithoutDecodingEndCodes()
    {
        int predictions = 0, pushes = 0, advances = 0, finishes = 0;
        var chunks = Lfm3SpeechGenerator.GenerateCore(Hidden(), embedding =>
        {
            advances++;
            Assert.Equal(Lfm3SpeechDepthformer.LanguageWidth, embedding.Length);
            return Hidden();
        }, 3, new Random(7), (_, _) => Logits(++predictions > 3), _ => Hidden(), codes =>
        {
            pushes++;
            Assert.All(codes, x => Assert.Equal(7, x));
            return [1, 2];
        }, () => { finishes++; return [3]; }).ToArray();
        Assert.Equal(6, predictions);
        Assert.Equal(1, pushes);
        Assert.Equal(1, advances);
        Assert.Equal(1, finishes);
        Assert.Equal(2, chunks.Length);
        Assert.Equal(Lfm3SpeechGenerator.StopReason.None, chunks[0].Reason);
        Assert.Equal(Lfm3SpeechGenerator.StopReason.EndOfSpeech, chunks[1].Reason);
        Assert.Equal(new float[] { 3 }, chunks[1].Samples);
    }

    [Fact]
    public void FrameLimit_FlushesAndReportsLimit()
    {
        int finishes = 0;
        var chunks = Lfm3SpeechGenerator.GenerateCore(Hidden(), _ => Hidden(), 1, new Random(2),
            (_, _) => Logits(false), _ => Hidden(), _ => [1],
            () => { finishes++; return [2]; }).ToArray();
        Assert.Equal(1, finishes);
        Assert.Equal(Lfm3SpeechGenerator.StopReason.FrameLimit, chunks[^1].Reason);
        Assert.Equal(new float[] { 2 }, chunks[^1].Samples);
    }

    [Fact]
    public void Cancellation_DiscardsTailAndFlushesOnce()
    {
        using var cancellation = new CancellationTokenSource();
        int finishes = 0;
        using var stream = Lfm3SpeechGenerator.GenerateCore(Hidden(), _ => Hidden(), 3, new Random(2),
            (_, _) => Logits(false), _ => Hidden(), _ => [1],
            () => { finishes++; return [2]; }, cancellation.Token).GetEnumerator();
        Assert.True(stream.MoveNext());
        cancellation.Cancel();
        Assert.Throws<OperationCanceledException>(() => stream.MoveNext());
        Assert.Equal(1, finishes);
    }

    [Fact]
    public void EarlyDisposal_CleansUpUnfinishedDecoder()
    {
        int finishes = 0;
        var stream = Lfm3SpeechGenerator.GenerateCore(Hidden(), _ => Hidden(), 3, new Random(2),
            (_, _) => Logits(false), _ => Hidden(), _ => [1],
            () => { finishes++; return [2]; }).GetEnumerator();
        Assert.True(stream.MoveNext());
        stream.Dispose();
        Assert.Equal(1, finishes);
    }

    [Fact]
    public void BadFeedbackWidth_CleansUpDecoder()
    {
        int finishes = 0;
        var stream = Lfm3SpeechGenerator.GenerateCore(Hidden(), _ => Hidden(), 3, new Random(2),
            (_, _) => Logits(false), _ => [0], _ => [1],
            () => { finishes++; return []; });
        Assert.Throws<InvalidDataException>(() => stream.ToArray());
        Assert.Equal(1, finishes);
    }
}
