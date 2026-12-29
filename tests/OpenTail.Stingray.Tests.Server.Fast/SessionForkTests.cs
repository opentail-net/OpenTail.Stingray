namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Plan 4.3: <c>POST /v1/sessions/{id}/fork</c>. The fake forward pass picks each next token from a hash of the whole history,
/// so a branch continues differently from its parent, and a cold run of the same history must reproduce it exactly. Prompts
/// are tokenised per character, so "beta" and "gamma" cannot collapse to the same tokens.
/// </summary>
public sealed class SessionForkTests : IDisposable
{
    private const int Eos = 31;
    private const int Vocab = 64;

    private readonly List<WebApplicationFactory<Program>> _factories = [];
    private readonly List<IDisposable> _resources = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
        foreach (var resource in _resources) resource.Dispose();
    }

    [Fact]
    public async Task Fork_EachBranch_EqualsAColdRunOfItsOwnHistory()
    {
        using var sessions = new HistorySessions();
        _resources.Add(sessions);
        var client = CreateClient(sessions);

        Guid parent = await CreateSessionAsync(client);
        await TurnAsync(client, parent, "alpha");
        Guid branch = await ForkAsync(client, parent);

        string parentSecond = await TurnAsync(client, parent, "beta");
        string branchSecond = await TurnAsync(client, branch, "gamma");

        string coldBeta = await ColdAsync(client, "alpha", "beta");
        string coldGamma = await ColdAsync(client, "alpha", "gamma");

        Assert.Equal(coldBeta, parentSecond);
        Assert.Equal(coldGamma, branchSecond);
        // Different histories must give different continuations, or the equality above proves nothing.
        Assert.NotEqual(coldBeta, coldGamma);
    }

    [Fact]
    public async Task Fork_OfAnUnknownSession_Is404()
    {
        using var sessions = new HistorySessions();
        _resources.Add(sessions);
        var client = CreateClient(sessions);

        var resp = await client.PostAsync($"/v1/sessions/{Guid.NewGuid()}/fork", content: null);

        Assert.Equal(HttpStatusCode.NotFound, resp.StatusCode);
    }

    [Fact]
    public async Task MultiModelFork_KeepsItsParentsModelAndSurvivesParentDeletion()
    {
        var first = new HistorySessions();
        var second = new HistorySessions();
        _resources.Add(first);
        _resources.Add(second);
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder => builder.ConfigureServices(services =>
            services.Configure<OpenTailStingrayServerOptions>(options =>
            {
                options.Models =
                [
                    new NamedModelOptions { Alias = "first", ModelPath = "/models/first.gguf",
                        EngineFactory = _ => new LoadedEngine(new FakeInferenceEngine("first"), "qwen4exp", null, SessionRuntime: first.Runtime) },
                    new NamedModelOptions { Alias = "second", ModelPath = "/models/second.gguf",
                        EngineFactory = _ => new LoadedEngine(new FakeInferenceEngine("second"), "qwen4exp", null, SessionRuntime: second.Runtime) },
                ];
            })));
        _factories.Add(factory);
        var client = factory.CreateClient();
        using var created = await client.PostAsJsonAsync("/v1/sessions", new { model = "second" });
        Assert.Equal(HttpStatusCode.Created, created.StatusCode);
        using var body = JsonDocument.Parse(await created.Content.ReadAsStringAsync());
        Guid parent = Guid.Parse(body.RootElement.GetProperty("id").GetString()!);
        await TurnAsync(client, parent, "alpha");
        Guid branch = await ForkAsync(client, parent);
        var registry = factory.Services.GetRequiredService<OpenTail.Stingray.Server.SessionModelRegistry>();
        Assert.True(registry.TryGet(new SessionId(parent), out var parentHandle));
        Assert.True(registry.TryGet(new SessionId(branch), out var branchHandle));
        Assert.Same(parentHandle.Runtime, branchHandle.Runtime);
        using var deleted = await client.DeleteAsync($"/v1/sessions/{parent}");
        Assert.Equal(HttpStatusCode.NoContent, deleted.StatusCode);
        Assert.False(registry.TryGet(new SessionId(parent), out _));
        Assert.True(registry.TryGet(new SessionId(branch), out _));
        Assert.NotEmpty(await TurnAsync(client, branch, "beta"));
    }

    [Fact]
    public async Task Fork_WithAnOlderCheckpoint_IsRefused()
    {
        using var sessions = new HistorySessions();
        var client = CreateClient(sessions);
        Guid id = await CreateSessionAsync(client);
        using var checkpoint = await client.PostAsync($"/v1/sessions/{id}/checkpoints", content: null);
        checkpoint.EnsureSuccessStatusCode();
        using var json = JsonDocument.Parse(await checkpoint.Content.ReadAsStringAsync());
        await TurnAsync(client, id, "alpha");
        using var fork = await client.PostAsJsonAsync($"/v1/sessions/{id}/fork", json.RootElement);
        Assert.Equal(HttpStatusCode.BadRequest, fork.StatusCode);
    }

    [Fact]
    public async Task Rollback_UnknownSessionAndMalformedCheckpoint_AreRefused()
    {
        using var sessions = new HistorySessions();
        var client = CreateClient(sessions);
        Guid id = await CreateSessionAsync(client);
        using var checkpoint = await client.PostAsync($"/v1/sessions/{id}/checkpoints", content: null);
        checkpoint.EnsureSuccessStatusCode();
        using var json = JsonDocument.Parse(await checkpoint.Content.ReadAsStringAsync());
        var body = new { checkpoint_token = json.RootElement.GetProperty("checkpoint_token").GetString(),
            committed_revision = json.RootElement.GetProperty("committed_revision").GetInt64() };
        using var missing = await client.PostAsJsonAsync($"/v1/sessions/{Guid.NewGuid()}/rollback", body);
        Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
        using var invalid = await client.PostAsJsonAsync($"/v1/sessions/{id}/rollback",
            new { checkpoint_token = "invalid!", committed_revision = 0L });
        Assert.Equal(HttpStatusCode.BadRequest, invalid.StatusCode);
    }

    private HttpClient CreateClient(IServerSessionRuntime sessions)
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(builder => builder.ConfigureServices(services =>
            {
                services.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("test-model"));
                services.AddSingleton(sessions);
            }));
        _factories.Add(factory);
        return factory.CreateClient();
    }

    private static async Task<Guid> CreateSessionAsync(HttpClient client)
    {
        var created = await client.PostAsync("/v1/sessions", content: null);
        Assert.Equal(HttpStatusCode.Created, created.StatusCode);
        using var json = JsonDocument.Parse(await created.Content.ReadAsStringAsync());
        return Guid.Parse(json.RootElement.GetProperty("id").GetString()!);
    }

    private static async Task<Guid> ForkAsync(HttpClient client, Guid parent)
    {
        var resp = await client.PostAsync($"/v1/sessions/{parent}/fork", content: null);
        Assert.Equal(HttpStatusCode.Created, resp.StatusCode);
        using var json = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        return Guid.Parse(json.RootElement.GetProperty("id").GetString()!);
    }

    private static async Task<long> RevisionAsync(HttpClient client, Guid id)
    {
        var resp = await client.GetAsync($"/v1/sessions/{id}");
        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        using var json = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        return json.RootElement.GetProperty("committed_revision").GetInt64();
    }

    /// <summary>One turn on <paramref name="id"/>, greedy, with the revision read just before it. Returns the generated text.</summary>
    private static async Task<string> TurnAsync(HttpClient client, Guid id, string prompt)
    {
        long revision = await RevisionAsync(client, id);
        var resp = await client.PostAsJsonAsync($"/v1/sessions/{id}/turns", new
        {
            append_prompt = prompt,
            expected_revision = revision,
            max_tokens = 6,
            temperature = 0f,
        });
        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
        return doc.RootElement.GetProperty("text").GetString()!;
    }

    /// <summary>A fresh session that runs <paramref name="first"/> then <paramref name="second"/>; returns the second turn's text.</summary>
    private static async Task<string> ColdAsync(HttpClient client, string first, string second)
    {
        Guid id = await CreateSessionAsync(client);
        await TurnAsync(client, id, first);
        return await TurnAsync(client, id, second);
    }

    private sealed class HistorySessions : IServerSessionRuntime, IDisposable
    {
        private readonly ContinuousBatchingEngine _engine =
            new(new HistoryForwardPass(), new HistoryTokenizer(), "test", maxBatchSize: 1);

        public HistorySessions() => Runtime = new HotSessionRuntime(_engine, new HistoryTokenizer());
        public HotSessionRuntime? Runtime { get; }
        public ColdSessionRuntime? ColdRuntime => null;
        public string? UnavailabilityReason => null;
        public void Dispose() => _engine.Dispose();
    }

    private sealed class HistoryTokenizer : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 0;
        public int EosTokenId => Eos;
        public int UnknownTokenId => 0;
        public int PadTokenId => Eos;
        public bool AddBosToken => false;
        public IReadOnlyCollection<int> EogTokenIds => [Eos];

        // One token per character, kept off the EOS id: the token stream then depends on the text.
        public IReadOnlyList<int> Encode(string text) => text.Select(c => 2 + c % 28).ToArray();
        public string Decode(IEnumerable<int> tokens) => string.Concat(tokens.Select(t => (char)('a' + t % 26)));
        public byte[] DecodeBytes(int token) => [(byte)('a' + token % 26)];
    }

    /// <summary>A cache holding the tokens it has processed. Rewinding truncates, and a prefix is a copy of the first tokens.</summary>
    private sealed class HistoryCache : IRewindableSequenceKvCache
    {
        public List<int> History { get; init; } = [];
        public int LogicalPosition => History.Count;
        public bool CanRewindTo(int logicalPosition) => logicalPosition >= 0 && logicalPosition <= History.Count;
        public void RewindTo(int logicalPosition) => History.RemoveRange(logicalPosition, History.Count - logicalPosition);
        public void Dispose() { }
    }

    /// <summary>Next token = a hash of the whole history, never EOS. Implements prefix capture and fork as a copy of the history.</summary>
    private sealed class HistoryForwardPass : IBatchedForwardPass, IPrefixCacheableBatchedForwardPass
    {
        public bool SnapKvEnabled => false;
        public long KvBytesPerToken => 1;
        public int MaxSeqLen => 512;
        public bool PrefillDequantCacheActive => false;
        public ISequenceKvCache CreateCache() => new HistoryCache();

        public int PrefixCacheBlockSize => 1;
        public bool RequiresExactPrefixBoundary => true;

        public ISequenceKvCache CapturePrefix(ISequenceKvCache cache, int prefixLength)
        {
            var source = Assert.IsType<HistoryCache>(cache);
            return new HistoryCache { History = source.History.Take(prefixLength).ToList() };
        }

        public ISequenceKvCache ForkPrefix(ISequenceKvCache prefix) =>
            new HistoryCache { History = [.. Assert.IsType<HistoryCache>(prefix).History] };

        public ReadOnlySpan<float> PrefillWithCache(IReadOnlyList<int> tokens, ISequenceKvCache cache, int startPos = 0)
        {
            var c = Assert.IsType<HistoryCache>(cache);
            if (c.History.Count > startPos) c.RewindTo(startPos);
            c.History.AddRange(tokens);
            return NextLogits(c.History);
        }

        public float[]?[] PrefillPackedMulti(ReadOnlyMemory<int>[] chunks, int[] startPos, ISequenceKvCache[] caches, bool[] wantLogits) =>
            throw new NotSupportedException();

        public float[][] BatchForwardMulti(int[] tokens, int[] positions, ISequenceKvCache[] caches)
        {
            var rows = new float[tokens.Length][];
            for (int i = 0; i < tokens.Length; i++)
            {
                var c = Assert.IsType<HistoryCache>(caches[i]);
                if (c.History.Count > positions[i]) c.RewindTo(positions[i]);
                c.History.Add(tokens[i]);
                rows[i] = NextLogits(c.History);
            }
            return rows;
        }

        /// <summary>FNV-1a over the whole history, mapped onto 2..61 and skipping EOS (31). A single nonzero logit: greedy picks it.</summary>
        private static float[] NextLogits(IReadOnlyList<int> history)
        {
            uint hash = 2166136261;
            foreach (int token in history) hash = (hash ^ (uint)token) * 16777619;
            int next = 2 + (int)(hash % 60);
            if (next >= Eos) next++;
            var logits = new float[Vocab];
            logits[next] = 1f;
            return logits;
        }
    }
}
