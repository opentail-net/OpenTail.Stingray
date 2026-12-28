namespace OpenTail.Stingray.Tests.Audio;

public sealed class SpeechStreamWindowsTests
{
    [Theory]
    [InlineData(2, 16000, false)]
    [InlineData(2, 24000, true)]
    [InlineData(30, 16000, true)]
    [InlineData(30, 24000, false)]
    public async Task ConsumesOversizedChunksAndFlushesTheTailOnce(int windowSeconds, int inputRate, bool irregular)
    {
        int windowSamples = windowSeconds * inputRate;
        int tailSamples = inputRate / 4;
        var audio = Enumerable.Range(0, 2 * windowSamples + tailSamples).Select(i => (float)i).ToArray();
        int prefix = irregular ? windowSamples / 3 : 0;
        using var pipeline = new RecordingPipeline(windowSeconds);
        var request = new SpeechToTextRequest { AudioSamples = [-1], SampleRate = inputRate, Language = "en" };

        async IAsyncEnumerable<ReadOnlyMemory<float>> ReadAudio()
        {
            if (prefix > 0)
                yield return audio.AsMemory(0, prefix);
            yield return audio.AsMemory(prefix, audio.Length - prefix);
            // The two full windows must be processed before requesting more input.
            Assert.Equal(2, pipeline.Requests.Count);
            await Task.Yield();
        }

        var segments = new List<SpeechSegment>();
        await foreach (var segment in pipeline.TranscribeStreamAsync(ReadAudio(), request, TestContext.Current.CancellationToken))
            segments.Add(segment);

        Assert.Equal(new[] { windowSamples, windowSamples, tailSamples }, pipeline.Requests.Select(r => r.AudioSamples.Length));
        Assert.Equal(3, segments.Count);
        for (int i = 0; i < segments.Count; i++)
        {
            var received = pipeline.Requests[i];
            Assert.Equal(inputRate, received.SampleRate);
            Assert.Equal("en", received.Language);
            Assert.True(audio.AsSpan(i * windowSamples, received.AudioSamples.Length).SequenceEqual(received.AudioSamples));
            Assert.Equal(TimeSpan.FromSeconds(i * windowSeconds), segments[i].Start);
            Assert.Equal(TimeSpan.FromSeconds(i * windowSeconds + (double)received.AudioSamples.Length / inputRate), segments[i].End);
        }
        Assert.Equal(-1f, Assert.Single(request.AudioSamples));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(37, 1)]
    [InlineData(32000, 1)]
    public async Task TranscribesOnlyNonemptyWindows(int samples, int expectedCalls)
    {
        using var pipeline = new RecordingPipeline(windowSeconds: 2);
        var request = new SpeechToTextRequest { AudioSamples = [] };

        var segments = new List<SpeechSegment>();
        await foreach (var segment in pipeline.TranscribeStreamAsync(ReadChunk(samples), request, TestContext.Current.CancellationToken))
            segments.Add(segment);

        Assert.Equal(expectedCalls, pipeline.Requests.Count);
        Assert.Equal(samples, pipeline.Requests.Sum(r => r.AudioSamples.Length));
        Assert.Equal(expectedCalls, segments.Count);
    }

    [Fact]
    public async Task AdvancesTheOffsetWhenAWindowProducesNoSegments()
    {
        using var pipeline = new RecordingPipeline(windowSeconds: 2, silentFirstWindow: true);
        var request = new SpeechToTextRequest { AudioSamples = [] };
        var segments = new List<SpeechSegment>();
        await foreach (var segment in pipeline.TranscribeStreamAsync(ReadChunk(48000), request, TestContext.Current.CancellationToken))
            segments.Add(segment);

        Assert.Equal(2, pipeline.Requests.Count);
        var tail = Assert.Single(segments);
        Assert.Equal(TimeSpan.FromSeconds(2), tail.Start);
        Assert.Equal(TimeSpan.FromSeconds(3), tail.End);
    }

    [Fact]
    public async Task CancellationStopsBetweenWindowsInAnOversizedChunk()
    {
        using var pipeline = new RecordingPipeline(windowSeconds: 2);
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        var request = new SpeechToTextRequest { AudioSamples = [] };

        await using var stream = pipeline.TranscribeStreamAsync(ReadChunk(64000), request).GetAsyncEnumerator(cts.Token);
        Assert.True(await stream.MoveNextAsync());
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => { await stream.MoveNextAsync(); });
        Assert.Single(pipeline.Requests);
    }

    private static async IAsyncEnumerable<ReadOnlyMemory<float>> ReadChunk(int samples)
    {
        yield return new float[samples];
        await Task.Yield();
    }

    private sealed class RecordingPipeline(int windowSeconds, bool silentFirstWindow = false) : ISpeechToTextPipeline
    {
        public string Architecture => "test";
        public int SampleRate => 16000;
        public List<SpeechToTextRequest> Requests { get; } = [];

        public SpeechToTextResult Transcribe(SpeechToTextRequest request)
        {
            Requests.Add(request);
            var duration = TimeSpan.FromSeconds((double)request.AudioSamples.Length / request.SampleRate);
            if (silentFirstWindow && Requests.Count == 1)
                return new SpeechToTextResult("", "en", duration, []);
            return new SpeechToTextResult("speech", "en", duration,
                [new SpeechSegment { Text = "speech", End = duration }]);
        }

        public IAsyncEnumerable<SpeechSegment> TranscribeStreamAsync(
            IAsyncEnumerable<ReadOnlyMemory<float>> audioStream, SpeechToTextRequest request, CancellationToken ct = default) =>
            SpeechStreamWindows.TranscribeAsync(this, audioStream, request, windowSeconds, ct);

        public void Dispose() { }
    }
}
