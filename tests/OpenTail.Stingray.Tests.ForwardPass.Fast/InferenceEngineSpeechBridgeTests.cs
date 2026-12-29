namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

public sealed class InferenceEngineSpeechBridgeTests
{
    private sealed class Tokenizer : ITokenizer
    {
        public IReadOnlyList<int> Encode(string text) => [0, 1];
        public string Decode(IEnumerable<int> tokens) => "";
        public byte[] DecodeBytes(int token) => [];
        public int VocabSize => 2;
        public int BosTokenId => 0;
        public int EosTokenId => 1;
        public int UnknownTokenId => 0;
        public int PadTokenId => 1;
        public bool AddBosToken => false;
    }

    private sealed class StubForward : IForwardPass
    {
        private readonly float[] _hidden = new float[2];
        private readonly float[] _logits = [1, 0];
        public int VocabSize => 2;
        public int MaxSeqLen { get; init; } = 8;
        public bool SupportsEmbeddingInput => true;
        public ReadOnlySpan<float> LastHidden => _hidden;
        public int Resets { get; private set; }
        public int LastPosition { get; private set; } = -1;
        public ReadOnlySpan<float> Prefill(IReadOnlyList<int> tokens, int startPos = 0)
        {
            _hidden[0] = 1;
            _hidden[1] = 2;
            return _logits;
        }
        public ReadOnlySpan<float> Forward(int token, int position) => _logits;
        public ReadOnlySpan<float> ForwardEmbedding(ReadOnlySpan<float> embedding, int position)
        {
            LastPosition = position;
            embedding.CopyTo(_hidden);
            return _logits;
        }
        public void ResetCache() { Resets++; Array.Clear(_hidden); }
        public void TruncateTo(int length) { }
        public void Dispose() { }
    }

    [Fact]
    public async Task Feedback_AdvancesPositionAndCopiesHiddenAndPcm()
    {
        var forward = new StubForward();
        using var engine = new InferenceEngine(forward, new Tokenizer(), "test", -1, -1);
        Func<float[], float[]>? escaped = null;
        IEnumerable<float[]> Generate(float[] initial, Func<float[], float[]> advance, CancellationToken ct)
        {
            escaped = advance;
            Assert.Equal(new float[] { 1, 2 }, initial);
            float[] next = advance([3, 4]);
            Assert.Equal(new float[] { 3, 4 }, next);
            Assert.Equal(new float[] { 1, 2 }, initial);
            float[] buffer = [7];
            yield return buffer;
            buffer[0] = 8;
            yield return buffer;
        }
        var chunks = new List<float[]>();
        await foreach (float[] pcm in engine.GenerateSpeechPcmAsync("test", 2, Generate)) chunks.Add(pcm);
        Assert.Equal(2, chunks.Count);
        Assert.Equal(7f, chunks[0][0]);
        Assert.Equal(8f, chunks[1][0]);
        Assert.Equal(2, forward.LastPosition);
        Assert.Equal(2, forward.Resets);
        Assert.Throws<InvalidOperationException>(() => escaped!([1, 2]));
    }

    [Fact]
    public async Task ContextLimit_RejectsFeedbackAndResetsCache()
    {
        var forward = new StubForward { MaxSeqLen = 2 };
        using var engine = new InferenceEngine(forward, new Tokenizer(), "test", -1, -1);
        IEnumerable<float[]> Generate(float[] initial, Func<float[], float[]> advance, CancellationToken ct)
        {
            advance([3, 4]);
            yield return [1];
        }
        async Task Consume()
        {
            await foreach (float[] _ in engine.GenerateSpeechPcmAsync("test", 2, Generate)) { }
        }
        await Assert.ThrowsAsync<ContextLimitExceededException>(Consume);
        Assert.Equal(2, forward.Resets);
        Assert.Equal(-1, forward.LastPosition);
    }

    [Fact]
    public async Task EarlyConsumerExit_DrainsWorkerBeforeReleasingGate()
    {
        var forward = new StubForward();
        using var engine = new InferenceEngine(forward, new Tokenizer(), "test", -1, -1);
        bool disposed = false;
        IEnumerable<float[]> Generate(float[] initial, Func<float[], float[]> advance, CancellationToken ct)
        {
            try { while (true) yield return [1]; }
            finally { disposed = true; }
        }
        var stream = engine.GenerateSpeechPcmAsync("test", 2, Generate).GetAsyncEnumerator();
        Assert.True(await stream.MoveNextAsync());
        await stream.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(disposed);
        Assert.Equal(0, engine.ActiveRequests);
        Assert.Equal(2, forward.Resets);
    }
}
