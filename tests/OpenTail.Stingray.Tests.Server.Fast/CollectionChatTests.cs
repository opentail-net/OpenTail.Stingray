using OpenTail.Stingray.Server.Collections;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// The chat use of collections (features plan 5.3): a chat request that names a collection is answered from its nearest
/// chunks, which go into the prompt before the question and come back as <c>stingray_sources</c>. Fake encoders and the
/// scripted fake engine, so no model runs.
/// </summary>
public sealed class CollectionChatTests : IDisposable
{
    private const string CatsDoc = "Cats sleep most of the day. Cats purr when they are content and happy at home.";

    private readonly List<WebApplicationFactory<Program>> _factories = [];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "stingray-collection-chat-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        foreach (var f in _factories) f.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public async Task ChatWithACollection_PutsTheExcerptBeforeTheQuestion_AndListsItsSources()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders());
        await Ingest(client, "lib", ("cats.md", CatsDoc));

        var resp = await Chat(client, "lib", "why do cats purr?", topN: 2);

        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        Assert.NotNull(engine.LastPrompt);
        string prompt = engine.LastPrompt!;
        int excerpt = prompt.IndexOf("[1] cats.md", StringComparison.Ordinal);
        int question = prompt.IndexOf("why do cats purr?", StringComparison.Ordinal);
        Assert.True(excerpt >= 0, "the excerpt is missing from the prompt");
        Assert.True(excerpt < question, "the excerpt must come before the question");
        Assert.Contains("collection 'lib'", prompt);

        var json = await resp.Content.ReadFromJsonAsync<JsonElement>();
        var sources = json.GetProperty("stingray_sources");
        Assert.True(sources.GetArrayLength() >= 1);
        Assert.Equal("cats.md", sources[0].GetProperty("document").GetString());
        Assert.Equal("lib", sources[0].GetProperty("collection").GetString());
    }

    [Fact]
    public async Task CopyDrafts_IncludeOnlyRetrievedDocuments_WhenOptedIn()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders());
        await Ingest(client, "lib", ("cats.md", CatsDoc));
        var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "m",
            messages = new[] { new { role = "user", content = "why do cats purr?" } },
            stingray_collection = "lib",
            stingray_collection_copy_drafts = true,
        });
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Contains(CatsDoc, Assert.Single(engine.LastSamplingParams!.CopyDraftDocuments!));
    }

    [Fact]
    public async Task ChatWithoutTheField_IsUntouched()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders());
        await Ingest(client, "lib", ("cats.md", CatsDoc));

        var resp = await client.PostAsJsonAsync("/v1/chat/completions",
            new { model = "m", messages = new[] { new { role = "user", content = "why do cats purr?" } } });

        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        Assert.DoesNotContain("excerpts of the collection", engine.LastPrompt ?? "");
        var json = await resp.Content.ReadFromJsonAsync<JsonElement>();
        Assert.False(json.TryGetProperty("stingray_sources", out _), "no collection was asked for, so no sources");
    }

    [Fact]
    public async Task WithoutAReranker_SourcesCarryTheCosineScore()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders(reranker: false));
        await Ingest(client, "plain", ("cats.md", CatsDoc));

        // The question is the chunk's own text: its cosine similarity is 1.0.
        var json = await (await Chat(client, "plain", CatsDoc)).Content.ReadFromJsonAsync<JsonElement>();

        var first = json.GetProperty("stingray_sources")[0];
        Assert.Equal("cats.md", first.GetProperty("document").GetString());
        Assert.True(first.GetProperty("score").GetSingle() > 0.999f);
    }

    [Fact]
    public async Task UnknownCollection_Is404_AndNoAnswerIsMade()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders());

        var resp = await Chat(client, "nothere", "why do cats purr?");

        Assert.Equal(HttpStatusCode.NotFound, resp.StatusCode);
        Assert.Null(engine.LastPrompt);
    }

    [Fact]
    public async Task TopNOutOfRange_IsA400()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders());
        await Ingest(client, "lib", ("cats.md", CatsDoc));

        var resp = await Chat(client, "lib", "why do cats purr?", topN: 0);

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
        Assert.Null(engine.LastPrompt);
    }

    [Fact]
    public async Task NoUserText_IsA400()
    {
        var engine = new FakeInferenceEngine("m");
        var client = CreateServer(engine, new CollectionEndpointTests.FakeCollectionEncoders());
        await Ingest(client, "lib", ("cats.md", CatsDoc));

        var resp = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "m",
            messages = new[] { new { role = "system", content = "be brief" } },
            stingray_collection = "lib",
        });

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
    }

    private HttpClient CreateServer(IInferenceEngine engine, ICollectionEncoders encoders)
    {
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton(engine);
            s.AddSingleton(encoders);
            s.Configure<OpenTailStingrayServerOptions>(o => o.CollectionsDirectory = _dir);
        }));
        _factories.Add(factory);
        return factory.CreateClient();
    }

    private static async Task Ingest(HttpClient client, string collection, params (string Name, string Text)[] docs)
    {
        var resp = await client.PostAsJsonAsync($"/v1/collections/{collection}/documents",
            new { documents = docs.Select(d => new { name = d.Name, text = d.Text }).ToArray() });
        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
    }

    private static Task<HttpResponseMessage> Chat(HttpClient client, string collection, string question, int? topN = null) =>
        client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "m",
            messages = new[] { new { role = "user", content = question } },
            stingray_collection = collection,
            stingray_collection_top_n = topN,
        });
}
