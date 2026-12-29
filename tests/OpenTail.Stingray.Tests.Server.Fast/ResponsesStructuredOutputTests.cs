namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Structured output on <c>/v1/responses</c> (features plan 7.1): <c>text.format</c> json_schema attaches the same grammar
/// constraint the chat route uses. Fake engine; no model runs.
/// </summary>
public sealed class ResponsesStructuredOutputTests : IDisposable
{
    private readonly List<WebApplicationFactory<Program>> _factories = [];

    public void Dispose()
    {
        foreach (var f in _factories) f.Dispose();
    }

    private static readonly object ValidSchema = new
    {
        type = "object",
        properties = new { answer = new { type = "string" } },
        required = new[] { "answer" },
    };

    [Fact]
    public async Task JsonSchemaFormat_AttachesTheSchemaConstraint()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/responses", new
        {
            model = "test-model",
            input = "hi",
            max_output_tokens = 10,
            text = new { format = new { type = "json_schema", name = "answer", schema = ValidSchema, strict = true } },
        });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.NotNull(fake.LastSamplingParams);
        var constraint = Assert.IsType<OpenTail.Stingray.Core.Grammar.JsonSchemaOutputConstraint>(fake.LastSamplingParams!.Constraint);
        Assert.False(constraint.OrderedProperties);
    }

    [Fact]
    public async Task NoTextFormat_NoConstraint()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/responses", new { model = "test-model", input = "hi", max_output_tokens = 10 });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Null(fake.LastSamplingParams!.Constraint);
    }

    [Fact]
    public async Task JsonObjectFormat_IsNotAnError_AndAddsNoConstraint()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/responses", new
        {
            model = "test-model", input = "hi", max_output_tokens = 10, text = new { format = new { type = "json_object" } },
        });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Null(fake.LastSamplingParams!.Constraint);
    }

    [Fact]
    public async Task JsonSchemaWithoutASchema_Is400()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/responses", new
        {
            model = "test-model", input = "hi", max_output_tokens = 10, text = new { format = new { type = "json_schema", name = "answer" } },
        });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("no schema was provided", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task JsonSchemaWithTools_Is400_NotSilentlyDropped()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/responses", new
        {
            model = "test-model",
            input = "hi",
            max_output_tokens = 10,
            tools = new[] { new { type = "function", name = "lookup", parameters = ValidSchema } },
            text = new { format = new { type = "json_schema", name = "answer", schema = ValidSchema } },
        });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("cannot be combined with tools", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task JsonSchemaWithoutAModelVocabulary_Is400()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, renderer: null);

        var response = await client.PostAsJsonAsync("/v1/responses", new
        {
            model = "test-model",
            input = "hi",
            max_output_tokens = 10,
            text = new { format = new { type = "json_schema", name = "answer", schema = ValidSchema } },
        });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("loaded model vocabulary", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task UnknownFormatType_Is400()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/responses", new
        {
            model = "test-model", input = "hi", max_output_tokens = 10, text = new { format = new { type = "xml" } },
        });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    [Fact]
    public async Task ChatSchema_WithThinkingButNoPrimedBlock_Is400()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "test-model",
            messages = new[] { new { role = "user", content = "hi" } },
            max_tokens = 10,
            enable_thinking = true,
            response_format = new { type = "json_schema", json_schema = new { name = "answer", schema = ValidSchema } },
        });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("cannot open a reasoning block", await response.Content.ReadAsStringAsync());
        Assert.Null(fake.LastSamplingParams);
    }

    [Fact]
    public async Task ChatSchema_WithNoThinkingFlag_IsServedWithTheConstraint()
    {
        var fake = new FakeInferenceEngine("test-model");
        var client = CreateClient(fake, RendererWithVocab());

        var response = await client.PostAsJsonAsync("/v1/chat/completions", new
        {
            model = "test-model",
            messages = new[] { new { role = "user", content = "hi" } },
            max_tokens = 10,
            response_format = new { type = "json_schema", json_schema = new { name = "answer", schema = ValidSchema } },
        });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.IsType<OpenTail.Stingray.Core.Grammar.JsonSchemaOutputConstraint>(fake.LastSamplingParams!.Constraint);
    }

    /// <summary>Bare-minimum tokenizer: the schema compiler needs a vocabulary, not real text.</summary>
    private sealed class MinimalTokenizer : ITokenizer
    {
        public int VocabSize => 8;
        public int BosTokenId => 0;
        public int EosTokenId => 0;
        public int UnknownTokenId => 0;
        public int PadTokenId => 0;
        public bool AddBosToken => false;
        public System.Collections.Immutable.ImmutableArray<int> EogTokenIds => [0];
        public IReadOnlyDictionary<string, int> SpecialTokens { get; } =
            new Dictionary<string, int>(StringComparer.Ordinal) { ["<tool_call>"] = 1 };
        public byte[] DecodeBytes(int token) => [];
        public IReadOnlyList<int> Encode(string text) => [];
        public string Decode(IEnumerable<int> tokens) => "";
    }

    private static ChatTemplateRenderer RendererWithVocab()
    {
        var renderer = new ChatTemplateRenderer("qwen2");
        renderer.Configure("qwen2", null, null, new GrammarVocabulary(new MinimalTokenizer()));
        return renderer;
    }

    private HttpClient CreateClient(FakeInferenceEngine fake, ChatTemplateRenderer? renderer)
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                if (renderer is not null) s.AddSingleton(renderer);
                s.AddSingleton<IInferenceEngine>(fake);
            }));
        _factories.Add(factory);
        return factory.CreateClient();
    }
}
