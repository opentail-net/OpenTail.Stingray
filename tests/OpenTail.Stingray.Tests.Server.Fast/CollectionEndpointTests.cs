using System.Text;
using OpenTail.Stingray.Server.Collections;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Document collections (features plan 5.2) against fake encoders: a bag-of-letters embedder and a word-overlap reranker, so
/// the tests need no model. Each test gets its own folder, which is deleted afterwards.
/// </summary>
public sealed class CollectionEndpointTests : IDisposable
{
    private const string CatsDoc = "Cats sleep most of the day. Cats purr when they are content and happy at home.";
    private const string TrainsDoc = "Steam trains burn coal to heat water. The boiler drives the pistons and the wheels.";

    private readonly List<WebApplicationFactory<Program>> _factories = [];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "stingray-collections-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        foreach (var f in _factories) f.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public async Task IngestThenQuery_RerankedBestChunkComesFirst_AndTheFileIsWritten()
    {
        var encoders = new FakeCollectionEncoders();
        var client = CreateServer(encoders);

        var added = await AddAsync(client, "docs", ("cats.md", CatsDoc), ("trains.md", TrainsDoc));
        Assert.Equal(HttpStatusCode.OK, added.StatusCode);
        var body = await added.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal(2, body.GetProperty("documents_added").GetInt32());
        Assert.True(body.GetProperty("chunks_added").GetInt32() >= 2);

        var answer = await Query(client, "docs", "why do cats purr");
        Assert.Equal(HttpStatusCode.OK, answer.StatusCode);
        var json = await answer.Content.ReadFromJsonAsync<JsonElement>();
        Assert.True(json.GetProperty("reranked").GetBoolean());
        Assert.Equal("fake-embed.gguf", json.GetProperty("embedding_model").GetString());
        var first = json.GetProperty("results")[0];
        Assert.Equal("cats.md", first.GetProperty("document").GetString());
        Assert.Contains("purr", first.GetProperty("text").GetString());

        Assert.True(File.Exists(Path.Combine(_dir, "docs.stcol")));
        Assert.Equal("STCOLLEC"u8.ToArray(), (await File.ReadAllBytesAsync(Path.Combine(_dir, "docs.stcol")))[..8]);
    }

    [Fact]
    public async Task QueryWithoutReranker_ReturnsCosineRanking_AndSaysSo()
    {
        var client = CreateServer(new FakeCollectionEncoders(reranker: false));
        await AddAsync(client, "plain", ("cats.md", CatsDoc), ("trains.md", TrainsDoc));

        // The query is the trains document itself, so its chunk has cosine 1.0 and ranks first.
        var json = await (await Query(client, "plain", TrainsDoc)).Content.ReadFromJsonAsync<JsonElement>();

        Assert.False(json.GetProperty("reranked").GetBoolean());
        var first = json.GetProperty("results")[0];
        Assert.Equal("trains.md", first.GetProperty("document").GetString());
        Assert.True(first.GetProperty("score").GetSingle() > 0.999f, "the identical chunk should score 1.0 by cosine");
    }

    [Fact]
    public async Task TheCollectionSurvivesARestart()
    {
        var first = CreateServer(new FakeCollectionEncoders());
        await AddAsync(first, "kept", ("cats.md", CatsDoc));

        var restarted = CreateServer(new FakeCollectionEncoders());
        var listed = await restarted.GetFromJsonAsync<JsonElement>("/v1/collections");
        Assert.Equal("kept", listed.GetProperty("data")[0].GetProperty("name").GetString());

        var json = await (await Query(restarted, "kept", "cats purr")).Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("cats.md", json.GetProperty("results")[0].GetProperty("document").GetString());
    }

    [Fact]
    public async Task QueryWithAnotherEmbeddingModel_IsRefusedWith409()
    {
        await AddAsync(CreateServer(new FakeCollectionEncoders("first-model.gguf")), "fixed", ("cats.md", CatsDoc));

        var other = CreateServer(new FakeCollectionEncoders("second-model.gguf"));
        var resp = await Query(other, "fixed", "cats");

        Assert.Equal(HttpStatusCode.Conflict, resp.StatusCode);
        Assert.Contains("first-model.gguf", await resp.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task AddingAgain_ReplacesTheDocumentsChunks()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        string longNotes = string.Concat(Enumerable.Repeat(CatsDoc + " ", 20)); // about 2,000 characters: two chunks
        await AddAsync(client, "replace", ("notes.md", longNotes));
        var before = await client.GetFromJsonAsync<JsonElement>("/v1/collections/replace");
        int chunksBefore = before.GetProperty("chunks").GetInt32();

        await AddAsync(client, "replace", ("notes.md", TrainsDoc));
        var after = await client.GetFromJsonAsync<JsonElement>("/v1/collections/replace");

        Assert.True(chunksBefore > 1);
        Assert.Equal(1, after.GetProperty("chunks").GetInt32());
        Assert.Equal("notes.md", after.GetProperty("document_names")[0].GetString());
        Assert.Equal(1, after.GetProperty("document_names").GetArrayLength());
    }

    [Theory]
    [InlineData(true, 800, 100)]
    [InlineData(false, 1200, 150)]
    public async Task UsualPieceSize_IsSmallerWithAReranker(bool reranker, int size, int shared)
    {
        var client = CreateServer(new FakeCollectionEncoders(reranker: reranker));
        await AddAsync(client, "usual", ("a.md", CatsDoc));
        var made = await client.GetFromJsonAsync<JsonElement>("/v1/collections/usual");
        Assert.Equal((size, shared), (made.GetProperty("chunk_chars").GetInt32(), made.GetProperty("overlap_chars").GetInt32()));
    }

    [Fact]
    public async Task PieceSize_IsChosenWithTheFirstDocuments_AndLaterOnesFollowIt()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        string notes = string.Concat(Enumerable.Repeat(CatsDoc + " ", 12));   // about 950 characters
        Task<HttpResponseMessage> Add(string name, int? size) =>
            client.PostAsJsonAsync("/v1/collections/small/documents", new { documents = new[] { new { name, text = notes } }, chunk_chars = size });

        Assert.Equal(HttpStatusCode.BadRequest, (await Add("a.md", 100)).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await Add("a.md", 400)).StatusCode);
        var made = await client.GetFromJsonAsync<JsonElement>("/v1/collections/small");
        Assert.Equal((400, 50), (made.GetProperty("chunk_chars").GetInt32(), made.GetProperty("overlap_chars").GetInt32()));
        int pieces = made.GetProperty("chunks").GetInt32();
        Assert.True(pieces >= 3);

        Assert.Equal(HttpStatusCode.OK, (await Add("b.md", null)).StatusCode);
        Assert.Equal(2 * pieces, (await client.GetFromJsonAsync<JsonElement>("/v1/collections/small")).GetProperty("chunks").GetInt32());
        var refused = await Add("c.md", 600);
        Assert.Equal(HttpStatusCode.Conflict, refused.StatusCode);
        Assert.Contains("400 characters", await refused.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task DeleteDocument_ThenCollection_ThenItIsGone()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        await AddAsync(client, "gone", ("cats.md", CatsDoc), ("trains.md", TrainsDoc));

        var docDeleted = await client.DeleteAsync("/v1/collections/gone/documents/trains.md");
        Assert.Equal(HttpStatusCode.OK, docDeleted.StatusCode);
        var again = await client.DeleteAsync("/v1/collections/gone/documents/trains.md");
        Assert.Equal(HttpStatusCode.NotFound, again.StatusCode);

        var collectionDeleted = await client.DeleteAsync("/v1/collections/gone");
        Assert.Equal(HttpStatusCode.OK, collectionDeleted.StatusCode);
        var missing = await client.GetAsync("/v1/collections/gone");
        Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
    }

    [Fact]
    public async Task InvalidNames_AreRefused()
    {
        var client = CreateServer(new FakeCollectionEncoders());

        var badCollection = await AddAsync(client, "bad name!", ("cats.md", CatsDoc));
        Assert.Equal(HttpStatusCode.BadRequest, badCollection.StatusCode);

        var badDocument = await AddAsync(client, "ok", ("bad\u0001name", CatsDoc));
        Assert.Equal(HttpStatusCode.BadRequest, badDocument.StatusCode);
    }

    [Fact]
    public async Task QueryAnUnknownCollection_Is404()
    {
        var client = CreateServer(new FakeCollectionEncoders());

        var resp = await Query(client, "nothere", "cats");

        Assert.Equal(HttpStatusCode.NotFound, resp.StatusCode);
    }

    [Fact]
    public async Task NoEmbeddingModel_Is501_AndNamesTheSetting()
    {
        var client = CreateServer(new FakeCollectionEncoders { EmbeddingIdentity = null });

        var resp = await AddAsync(client, "unset", ("cats.md", CatsDoc));

        Assert.Equal(HttpStatusCode.NotImplemented, resp.StatusCode);
        Assert.Contains("STINGRAY_EMBEDDING_MODEL", await resp.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task DuplicateDocumentNames_InOneRequest_AreRefused()
    {
        var client = CreateServer(new FakeCollectionEncoders());

        var resp = await AddAsync(client, "dupes", ("cats.md", CatsDoc), ("cats.md", TrainsDoc));

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
    }

    [Fact]
    public async Task DamagedFile_IsA500_NotASilentEmptyCollection()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        await AddAsync(client, "cut", ("cats.md", CatsDoc));
        string path = Path.Combine(_dir, "cut.stcol");
        byte[] whole = await File.ReadAllBytesAsync(path);
        await File.WriteAllBytesAsync(path, whole[..(whole.Length - 20)]);

        var resp = await client.GetAsync("/v1/collections/cut");

        Assert.Equal(HttpStatusCode.InternalServerError, resp.StatusCode);
    }

    [Fact]
    public async Task List_ShowsADamagedCollectionWithItsReason_AndTheOthersAsUsual()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        await AddAsync(client, "cut", ("cats.md", CatsDoc));
        await AddAsync(client, "good", ("cats.md", CatsDoc), ("more.md", CatsDoc));
        await AddAsync(client, "header", ("cats.md", CatsDoc));
        string cut = Path.Combine(_dir, "cut.stcol"), header = Path.Combine(_dir, "header.stcol");
        byte[] whole = await File.ReadAllBytesAsync(cut);
        await File.WriteAllBytesAsync(cut, whole[..(whole.Length - 20)]);
        byte[] bad = await File.ReadAllBytesAsync(header);
        bad[16] = (byte)'x'; // the first byte of the JSON header
        await File.WriteAllBytesAsync(header, bad);

        using var list = System.Text.Json.JsonDocument.Parse(await client.GetStringAsync("/v1/collections"));
        var items = list.RootElement.GetProperty("data").EnumerateArray().ToDictionary(e => e.GetProperty("name").GetString()!);

        Assert.Equal(3, items.Count);
        Assert.Contains("truncated", items["cut"].GetProperty("error").GetString());
        Assert.Contains("JSON", items["header"].GetProperty("error").GetString());
        using var one = System.Text.Json.JsonDocument.Parse(await client.GetStringAsync("/v1/collections/good"));
        Assert.Equal(2, items["good"].GetProperty("documents").GetInt32());
        Assert.Equal(one.RootElement.GetProperty("chunks").GetInt32(), items["good"].GetProperty("chunks").GetInt32());
        Assert.False(items["good"].TryGetProperty("error", out _));
        Assert.Equal(HttpStatusCode.InternalServerError, (await client.GetAsync("/v1/collections/header")).StatusCode);
    }

    [Fact]
    public async Task EmbedderFailure_IsA501_WithItsMessage()
    {
        var encoders = new FakeCollectionEncoders { Unavailable = true };
        var client = CreateServer(encoders);

        var resp = await AddAsync(client, "down", ("cats.md", CatsDoc));

        Assert.Equal(HttpStatusCode.NotImplemented, resp.StatusCode);
        Assert.Contains("fake embedder is down", await resp.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task LongDocument_IsEmbeddedInBatches()
    {
        var encoders = new FakeCollectionEncoders();
        var client = CreateServer(encoders);
        string longText = string.Concat(Enumerable.Repeat(CatsDoc + " ", 1000)); // about 100,000 characters: about 95 chunks

        var resp = await AddAsync(client, "long", ("long.md", longText));

        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        int chunks = (await resp.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("chunks_added").GetInt32();
        Assert.True(chunks > CollectionEndpoints.EmbedBatchSize, $"the test needs more chunks than one batch; got {chunks}.");
        Assert.Equal((chunks + CollectionEndpoints.EmbedBatchSize - 1) / CollectionEndpoints.EmbedBatchSize, encoders.EmbedCalls);
    }

    private HttpClient CreateServer(ICollectionEncoders encoders)
    {
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("m"));
            s.AddSingleton(encoders);
            s.Configure<OpenTailStingrayServerOptions>(o => o.CollectionsDirectory = _dir);
        }));
        _factories.Add(factory);
        return factory.CreateClient();
    }

    private static Task<HttpResponseMessage> AddAsync(HttpClient client, string collection, params (string Name, string Text)[] docs) =>
        client.PostAsJsonAsync($"/v1/collections/{collection}/documents",
            new { documents = docs.Select(d => new { name = d.Name, text = d.Text }).ToArray() });

    private static Task<HttpResponseMessage> Query(HttpClient client, string collection, string query) =>
        client.PostAsJsonAsync($"/v1/collections/{collection}/query", new { query, top_n = 2 });

    private const string KeywordQuestion = "How many CPU threads does the Qwen4 server example use?";

    /// <summary>
    /// Two documents for the keyword pool. The reversed question has the same letters, so the fake embedder ranks it first by cosine, and no
    /// word in common, so the fake reranker scores it zero. The other document holds the answer, which the keyword pool must bring in.
    /// </summary>
    private static readonly (string Name, string Text)[] KeywordDocuments =
    [
        ("reversed.md", new string(KeywordQuestion.Reverse().ToArray())),
        ("server.md", "The Qwen4 server example sets CPU threads with STINGRAY_CPU_THREADS 12."),
    ];

    [Fact]
    public async Task Query_without_a_keyword_pool_takes_only_the_nearest_chunks_so_the_answer_is_out_of_reach()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        Assert.Equal(HttpStatusCode.OK, (await AddAsync(client, "kw", KeywordDocuments)).StatusCode);

        var response = await client.PostAsJsonAsync("/v1/collections/kw/query", new { query = KeywordQuestion, top_k = 1, top_n = 1, lexical_pool = 0 });

        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("reversed.md", body.GetProperty("results")[0].GetProperty("document").GetString());
    }

    [Fact]
    public async Task Query_without_the_lexical_pool_field_uses_the_default_pool()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        Assert.Equal(HttpStatusCode.OK, (await AddAsync(client, "kw", KeywordDocuments)).StatusCode);

        var response = await client.PostAsJsonAsync("/v1/collections/kw/query", new { query = KeywordQuestion, top_k = 1, top_n = 1 });

        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("server.md", body.GetProperty("results")[0].GetProperty("document").GetString());
    }

    [Fact]
    public async Task Query_with_a_keyword_pool_adds_the_chunk_that_shares_a_keyword_and_the_reranker_picks_it()
    {
        var client = CreateServer(new FakeCollectionEncoders());
        Assert.Equal(HttpStatusCode.OK, (await AddAsync(client, "kw", KeywordDocuments)).StatusCode);

        var response = await client.PostAsJsonAsync("/v1/collections/kw/query", new { query = KeywordQuestion, top_k = 1, top_n = 1, lexical_pool = 1 });

        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        var first = body.GetProperty("results")[0];
        Assert.Equal("server.md", first.GetProperty("document").GetString());
        Assert.Contains("STINGRAY_CPU_THREADS", first.GetProperty("text").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Query_with_a_keyword_pool_but_no_reranker_still_ranks_by_cosine()
    {
        // Without a reranker the keyword pool does not apply: the answer is the cosine ranking, as before.
        var client = CreateServer(new FakeCollectionEncoders(reranker: false));
        Assert.Equal(HttpStatusCode.OK, (await AddAsync(client, "kw", KeywordDocuments)).StatusCode);

        var response = await client.PostAsJsonAsync("/v1/collections/kw/query", new { query = KeywordQuestion, top_k = 1, top_n = 1, lexical_pool = 1 });

        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("reversed.md", body.GetProperty("results")[0].GetProperty("document").GetString());
        Assert.False(body.GetProperty("reranked").GetBoolean());
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(51)]
    public async Task Query_with_a_keyword_pool_out_of_range_is_400(int lexicalPool)
    {
        var client = CreateServer(new FakeCollectionEncoders());
        Assert.Equal(HttpStatusCode.OK, (await AddAsync(client, "kw", KeywordDocuments)).StatusCode);

        var response = await client.PostAsJsonAsync("/v1/collections/kw/query", new { query = KeywordQuestion, lexical_pool = lexicalPool });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("lexical_pool must be from 0 to 50", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
    }

    /// <summary>A bag of letters, unit length: documents that share words share letters, which is enough for a fake.</summary>
    [Theory]
    [InlineData("Qwen3-Embedding-0.6B-Q8_0.gguf", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:cats")]
    [InlineData("bge-m3-Q8_0.gguf", "cats")]
    public async Task AQuestion_GetsTheInstructionItsModelExpects(string model, string expected)
    {
        var encoders = new FakeCollectionEncoders(model);
        await ((ICollectionEncoders)encoders).EmbedQueryAsync("cats", default);
        Assert.Equal([expected], encoders.LastTexts);
    }

    internal sealed class FakeCollectionEncoders(string modelFile = "fake-embed.gguf", bool reranker = true) : ICollectionEncoders
    {
        public CollectionEncoderIdentity? EmbeddingIdentity { get; init; } = new(modelFile, 4321);

        public bool RerankerConfigured { get; } = reranker;

        public bool Unavailable { get; init; }

        public int EmbedCalls { get; private set; }

        public IReadOnlyList<string> LastTexts { get; private set; } = [];

        public Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, CancellationToken ct)
        {
            if (Unavailable) throw new CollectionEncoderException("the fake embedder is down");
            EmbedCalls++;
            LastTexts = texts;
            return Task.FromResult(texts.Select(Histogram).ToArray());
        }

        public Task<IReadOnlyList<(int Index, float Score)>> RerankAsync(string query, IReadOnlyList<string> documents, int topN, CancellationToken ct)
        {
            HashSet<string> queryWords = Words(query);
            var scored = documents
                .Select((d, i) =>
                {
                    HashSet<string> docWords = Words(d);
                    int shared = queryWords.Count(w => docWords.Contains(w));
                    return (Index: i, Score: queryWords.Count == 0 ? 0f : (float)shared / queryWords.Count);
                })
                .OrderByDescending(s => s.Score)
                .ThenBy(s => s.Index)
                .Take(topN)
                .ToArray();
            return Task.FromResult<IReadOnlyList<(int Index, float Score)>>(scored);
        }

        private static float[] Histogram(string text)
        {
            var v = new float[26];
            foreach (char c in text.ToLowerInvariant())
                if (c is >= 'a' and <= 'z') v[c - 'a']++;
            float norm = MathF.Sqrt(v.Sum(x => x * x));
            if (norm > 0) for (int i = 0; i < v.Length; i++) v[i] /= norm;
            return v;
        }

        private static HashSet<string> Words(string text) =>
            text.ToLowerInvariant().Split([' ', '.', ',', '!', '?', '\n'], StringSplitOptions.RemoveEmptyEntries).ToHashSet(StringComparer.Ordinal);
    }
}

public sealed class CollectionChunkerTests
{
    [Fact]
    public void Split_UsesWindowsWithTheDefaultOverlap()
    {
        string text = string.Concat(Enumerable.Range(0, 3000).Select(i => (char)('A' + i % 26)));

        var chunks = CollectionChunker.Split(text);

        Assert.All(chunks, c => Assert.True(c.Length <= CollectionChunker.DefaultChunkChars));
        // The second window starts 150 characters before the first one ends.
        Assert.Equal(text.Substring(1050, 1200), chunks[1]);
        Assert.Equal(text.Substring(0, 1200), chunks[0]);
    }

    [Fact]
    public void Split_BlankText_GivesNoChunks()
    {
        Assert.Empty(CollectionChunker.Split(""));
        Assert.Empty(CollectionChunker.Split("   \n\t  "));
    }

    [Fact]
    public void Split_NeverEndsAChunkInsideASurrogatePair()
    {
        string emoji = string.Concat(Enumerable.Repeat("\U0001F600", 700)); // 1,400 UTF-16 units

        // 1,201 units: the window would end on the first half of a pair, so it must step back one unit.
        var chunks = CollectionChunker.Split(emoji, chunkChars: 1201, overlapChars: 150);

        Assert.True(chunks.Count > 1);
        Assert.All(chunks, c => Assert.False(char.IsHighSurrogate(c[^1]), "a chunk ends with half a surrogate pair"));
    }

    [Fact]
    public void Split_OverlapAtLeastTheChunk_IsRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => CollectionChunker.Split("abc", chunkChars: 10, overlapChars: 10));
    }
}
