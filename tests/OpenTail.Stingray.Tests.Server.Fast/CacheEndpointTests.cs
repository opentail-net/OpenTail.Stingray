using System.Collections.Concurrent;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Wire contract of the saved document cache endpoints (<c>/v1/caches</c>) against an in-memory engine that keeps exact states.
/// The engine's token ids are the characters of the text, so a saved state is identified by its document exactly.
/// Each test gets its own folder, which is deleted afterwards and nothing else.
/// </summary>
public sealed class CacheEndpointTests : IDisposable
{
    private const string BookText = "Chapter one. It was a dark and stormy night, and the lighthouse keeper wrote.";

    private readonly List<WebApplicationFactory<Program>> _factories = [];
    private readonly List<string> _dirs = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
        foreach (var dir in _dirs)
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
    }

    /// <summary>
    /// Keeps a state for the canonical prefix of the last generation. Export returns it, Import pins a state (false when the
    /// tokens are already pinned), Release unpins. The pin budget makes Import throw <see cref="InvalidOperationException"/>
    /// the way the real engine refuses a state it cannot hold.
    /// </summary>
    private sealed class StateEngine(long pinBudgetBytes = long.MaxValue) : IInferenceEngine, ISavedPrefixStateHost
    {
        private const int StateBytes = 4096;
        private readonly Dictionary<string, long> _pinned = new(StringComparer.Ordinal);
        private string? _lastCanonical;

        public bool SupportsSavedPrefixStates { get; init; } = true;
        public ConcurrentQueue<SavedPrefixState> Imported { get; } = new();
        public ConcurrentQueue<int[]> Released { get; } = new();
        public SavedPrefixState? LastExported { get; private set; }

        public string ModelId => "fake-qwen4";
        public int QueueDepth => 0;
        public int ActiveRequests => 0;
        public bool PrefixCacheEnabled => true;
        public long PrefillTokensReused => 0;

        public async IAsyncEnumerable<GenerateChunk> GenerateChunksAsync(
            string prompt,
            SamplingParams sp,
            [EnumeratorCancellation] CancellationToken ct = default,
            string? canonicalHistoryPrefix = null)
        {
            _lastCanonical = canonicalHistoryPrefix;
            await Task.Yield();
            yield return new GenerateChunk(GenerateChunkKind.Text, "ok");
        }

        public Task<SavedPrefixState?> ExportPrefixStateAsync(string prefixText, CancellationToken ct = default)
        {
            if (!SupportsSavedPrefixStates || prefixText != _lastCanonical)
                return Task.FromResult<SavedPrefixState?>(null);
            LastExported = new SavedPrefixState(Tokens(prefixText), StateFor(prefixText));
            return Task.FromResult<SavedPrefixState?>(LastExported);
        }

        /// <summary>When set, an import waits for this gate first: a test holds the startup load open to see what a request does meanwhile.</summary>
        public TaskCompletionSource? HoldImports { get; init; }

        public async Task<bool> ImportPrefixStateAsync(SavedPrefixState state, CancellationToken ct = default)
        {
            if (HoldImports is { } gate) await gate.Task.WaitAsync(ct);
            return await ImportNow(state, ct);
        }

        private Task<bool> ImportNow(SavedPrefixState state, CancellationToken ct)
        {
            if (!SupportsSavedPrefixStates) throw new NotSupportedException();
            Imported.Enqueue(state);
            string key = Key(state.Tokens);
            if (_pinned.ContainsKey(key)) return Task.FromResult(false);
            long pinnedBytes = _pinned.Values.Sum();
            if (pinnedBytes + state.State.Length > pinBudgetBytes)
                throw new InvalidOperationException("The pinned prefix states would exceed the prefix-cache budget.");
            _pinned[key] = state.State.Length;
            return Task.FromResult(true);
        }

        public Task<bool> ReleasePrefixStateAsync(IReadOnlyList<int> tokens, CancellationToken ct = default)
        {
            Released.Enqueue(tokens.ToArray());
            return Task.FromResult(_pinned.Remove(Key(tokens)));
        }

        private static int[] Tokens(string text) => text.Select(c => (int)c).ToArray();

        private static string Key(IReadOnlyList<int> tokens) => string.Join(",", tokens);

        private static byte[] StateFor(string text)
        {
            var state = new byte[StateBytes];
            for (int i = 0; i < state.Length; i++)
                state[i] = (byte)((i * 31 + text.Length) & 0xFF);
            return state;
        }
    }

    private string NewDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "stingray-cache-tests", Guid.NewGuid().ToString("N"));
        _dirs.Add(dir);
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static string WriteModel(string dir, string content)
    {
        string path = Path.Combine(dir, "model.gguf");
        File.WriteAllText(path, content);
        return path;
    }

    private HttpClient CreateServer(
        IInferenceEngine engine,
        string cacheDir,
        string? modelPath = null,
        bool autoLoad = false,
        double maxGb = 50,
        string architecture = "qwen2")
    {
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(engine);
            s.Configure<OpenTailStingrayServerOptions>(o =>
            {
                o.CacheDirectory = cacheDir;
                o.CacheAutoLoad = autoLoad;
                o.CacheMaxGb = maxGb;
                o.ModelPath = modelPath;
                o.Architecture = architecture;
            });
        }));
        _factories.Add(factory);
        return factory.CreateClient();
    }

    private static object Document(string name, string text) => new
    {
        name,
        messages = new object[]
        {
            new { role = "system", content = "You summarise books." },
            new { role = "user", content = text },
        },
    };

    [Fact]
    public async Task Create_WithoutSavedStateSupport_Is501()
    {
        var dir = NewDir();

        var plainEngine = CreateServer(new FakeInferenceEngine("m"), dir);
        var plain = await plainEngine.PostAsJsonAsync("/v1/caches", Document("book", BookText));
        Assert.Equal(HttpStatusCode.NotImplemented, plain.StatusCode);
        Assert.Contains("STINGRAY_MAX_BATCH", await plain.Content.ReadAsStringAsync());

        var unsupported = CreateServer(new StateEngine { SupportsSavedPrefixStates = false }, dir);
        var refused = await unsupported.PostAsJsonAsync("/v1/caches", Document("book", BookText));
        Assert.Equal(HttpStatusCode.NotImplemented, refused.StatusCode);

        Assert.Empty(Directory.GetFiles(dir));
    }

    [Theory]
    [InlineData("")]
    [InlineData("../escape")]
    [InlineData("has space")]
    [InlineData(".hidden")]
    [InlineData("bad/slash")]
    public async Task Create_BadName_Is400(string name)
    {
        var dir = NewDir();
        var client = CreateServer(new StateEngine(), dir);

        var resp = await client.PostAsJsonAsync("/v1/caches", Document(name, BookText));

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        Assert.Empty(Directory.GetFiles(dir));
    }

    [Fact]
    public async Task Create_WithNoMessages_Is400()
    {
        var client = CreateServer(new StateEngine(), NewDir());

        var resp = await client.PostAsJsonAsync("/v1/caches", new { name = "book", messages = Array.Empty<object>() });

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
    }

    [Fact]
    public async Task Save_ListsIt_AndAfterARestartLoadsIdenticalState()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var first = new StateEngine();
        var client = CreateServer(first, dir, model);

        var save = await client.PostAsJsonAsync("/v1/caches", Document("book", BookText));

        Assert.Equal(HttpStatusCode.OK, save.StatusCode);
        var saved = await save.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("book", saved.GetProperty("name").GetString());
        Assert.True(saved.GetProperty("loaded").GetBoolean());
        Assert.True(saved.GetProperty("bytes").GetInt64() > 0);
        var exported = first.LastExported!;
        Assert.Equal(exported.Tokens.Length, saved.GetProperty("tokens").GetInt32());
        Assert.True(File.Exists(Path.Combine(dir, "book.stgcache")));

        var list = await client.GetFromJsonAsync<JsonElement>("/v1/caches");
        var entry = list.GetProperty("data")[0];
        Assert.Equal("book", entry.GetProperty("name").GetString());
        Assert.True(entry.GetProperty("compatible").GetBoolean());
        Assert.True(entry.GetProperty("loaded").GetBoolean());

        // A restart: a new engine and a new server over the same folder.
        var second = new StateEngine();
        var restarted = CreateServer(second, dir, model);
        var listed = await restarted.GetFromJsonAsync<JsonElement>("/v1/caches");
        Assert.True(listed.GetProperty("data")[0].GetProperty("compatible").GetBoolean());
        Assert.False(listed.GetProperty("data")[0].GetProperty("loaded").GetBoolean());

        var load = await restarted.PostAsync("/v1/caches/book/load", null);

        Assert.Equal(HttpStatusCode.OK, load.StatusCode);
        var imported = Assert.Single(second.Imported);
        Assert.Equal(exported.Tokens, imported.Tokens);
        // The loaded state is read from the file, so compare the bytes each body yields, not the body objects.
        Assert.Equal(StateBytes(exported.State), StateBytes(imported.State));
    }

    private static byte[] StateBytes(OpenTail.Stingray.Engine.SavedStateBody body)
    {
        using var stream = body.OpenRead();
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        return copy.ToArray();
    }

    [Fact]
    public async Task Load_UnknownName_Is404()
    {
        var client = CreateServer(new StateEngine(), NewDir());

        var resp = await client.PostAsync("/v1/caches/nothere/load", null);

        Assert.Equal(HttpStatusCode.NotFound, resp.StatusCode);
    }

    [Fact]
    public async Task Load_CorruptState_Is409MentioningTheChecksum()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var client = CreateServer(new StateEngine(), dir, model);
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).StatusCode);

        // The state is the last section of the file: flipping its last byte breaks the SHA-256 in the header.
        string path = Path.Combine(dir, "book.stgcache");
        byte[] bytes = File.ReadAllBytes(path);
        bytes[^1] ^= 0xFF;
        File.WriteAllBytes(path, bytes);

        var restarted = CreateServer(new StateEngine(), dir, model);
        var resp = await restarted.PostAsync("/v1/caches/book/load", null);

        Assert.Equal(HttpStatusCode.Conflict, resp.StatusCode);
        var body = await resp.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Contains("checksum does not match", body.GetProperty("message").GetString());
    }

    [Fact]
    public async Task Load_ChangedChatTemplate_Is409NamingTheTemplate()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var client = CreateServer(new StateEngine(), dir, model, architecture: "qwen2");
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).StatusCode);

        var second = new StateEngine();
        // "llama" selects the Llama 3 fallback template, which renders differently from the ChatML fallback of "qwen2".
        var restarted = CreateServer(second, dir, model, architecture: "llama");
        var resp = await restarted.PostAsync("/v1/caches/book/load", null);

        Assert.Equal(HttpStatusCode.Conflict, resp.StatusCode);
        var body = await resp.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Contains("chat template", body.GetProperty("message").GetString());
        Assert.Empty(second.Imported);
    }

    [Fact]
    public async Task Load_ChangedModelFile_Is409NamingTheModelFile()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var client = CreateServer(new StateEngine(), dir, model);
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).StatusCode);

        // Same path, different checkpoint: the size and the header hash both change.
        WriteModel(dir, "model-B with more bytes");
        var restarted = CreateServer(new StateEngine(), dir, model);
        var resp = await restarted.PostAsync("/v1/caches/book/load", null);

        Assert.Equal(HttpStatusCode.Conflict, resp.StatusCode);
        var body = await resp.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Contains("model file", body.GetProperty("message").GetString());
    }

    [Fact]
    public async Task Delete_RemovesTheFileAndReleasesThePinnedState()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var engine = new StateEngine();
        var client = CreateServer(engine, dir, model);
        var saved = await (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).Content
            .ReadFromJsonAsync<JsonElement>();
        Assert.True(saved.GetProperty("loaded").GetBoolean());

        var resp = await client.DeleteAsync("/v1/caches/book");

        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        Assert.False(File.Exists(Path.Combine(dir, "book.stgcache")));
        var released = Assert.Single(engine.Released);
        Assert.Equal(engine.LastExported!.Tokens, released);
        var list = await client.GetFromJsonAsync<JsonElement>("/v1/caches");
        Assert.Empty(list.GetProperty("data").EnumerateArray());
    }

    [Fact]
    public async Task Create_OverTheDiskBudget_Is507AndWritesNothing()
    {
        var dir = NewDir();
        // About one byte of budget: no state fits.
        var client = CreateServer(new StateEngine(), dir, maxGb: 1e-9);

        var resp = await client.PostAsJsonAsync("/v1/caches", Document("book", BookText));

        Assert.Equal((HttpStatusCode)507, resp.StatusCode);
        Assert.Empty(Directory.GetFiles(dir));
    }

    [Fact]
    public async Task Load_WhenTheEngineRefusesThePin_Is507()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var client = CreateServer(new StateEngine(), dir, model);
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).StatusCode);

        var restarted = CreateServer(new StateEngine(pinBudgetBytes: 1), dir, model);
        var resp = await restarted.PostAsync("/v1/caches/book/load", null);

        Assert.Equal((HttpStatusCode)507, resp.StatusCode);
        Assert.True(File.Exists(Path.Combine(dir, "book.stgcache")));
    }

    [Fact]
    public async Task Chat_SentWhileTheStartupLoadRuns_WaitsForTheLoad()
    {
        // The regression: a question sent during the autoload ran without the cache and re-read the document (features plan 7.4).
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var client = CreateServer(new StateEngine(), dir, model);
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).StatusCode);

        var gate = new TaskCompletionSource();
        var second = new StateEngine { HoldImports = gate };
        var held = CreateServer(second, dir, model, autoLoad: true);

        var chat = held.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "fake-qwen4",
            messages = new[] { new { role = "user", content = "hi" } },
            max_tokens = 8,
        });
        await Task.Delay(400);
        Assert.False(chat.IsCompleted, "the chat request ran before the startup load finished");
        Assert.Empty(second.Imported);

        gate.SetResult();
        var resp = await chat;
        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        Assert.Single(second.Imported);
    }

    [Fact]
    public async Task Startup_AutoLoadsCompatibleCachesWithoutARequest()
    {
        var dir = NewDir();
        string model = WriteModel(dir, "model-A");
        var client = CreateServer(new StateEngine(), dir, model);
        Assert.Equal(HttpStatusCode.OK, (await client.PostAsJsonAsync("/v1/caches", Document("book", BookText))).StatusCode);

        var second = new StateEngine();
        _ = CreateServer(second, dir, model, autoLoad: true);

        // The autoloader runs in the background after the host starts; wait for it with a bound.
        for (int i = 0; i < 200 && second.Imported.IsEmpty; i++)
            await Task.Delay(25);
        Assert.Single(second.Imported);
    }
}
