using System.Text;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Server-side tool loop (STINGRAY_MCP_CONFIG, STINGRAY_SERVER_TOOLS, the <c>stingray_tools</c> request field): the
/// model's calls to server tools run on the server, their results go back to the model, and the client gets the
/// final answer. The fake engine scripts each model turn; the fake tool source records the calls it receives.
/// </summary>
public sealed class ServerToolLoopTests : IDisposable
{
    // The qwen3coder adapter's XML call form, naming the server tool as <server>__<tool>.
    private const string LookupCall = "<function=fake__lookup>\n<parameter=query>weather in Paris</parameter>\n</function>";
    private const string LookupResult = "Paris: 18 C, cloudy";

    private readonly List<WebApplicationFactory<Program>> _factories = new();

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
    }

    /// <summary>A tool source with one tool, <c>lookup</c>. Records each call; <paramref name="call"/> decides the result.</summary>
    private sealed class FakeToolSource(string name, Func<string, JsonElement, string>? call = null, TimeSpan takes = default, TimeSpan longest = default) : IServerToolSource
    {
        public TimeSpan LongestCall => longest;
        public string Name { get; } = name;
        public List<(string Tool, string Arguments)> Calls { get; } = new();

        public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
            Task.FromResult<IReadOnlyList<ServerToolDefinition>>(
            [
                new ServerToolDefinition("lookup", "Look up the weather for a place",
                    JsonSerializer.SerializeToElement(new
                    {
                        type = "object",
                        properties = new { query = new { type = "string" } },
                        required = new[] { "query" },
                    })),
            ]);

        public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
        {
            Calls.Add((tool, arguments.GetRawText()));
            await Task.Delay(takes, ct);
            return call is null ? LookupResult : call(tool, arguments);
        }
    }

    private sealed class OverlappingToolSource : IServerToolSource
    {
        private readonly TaskCompletionSource _bothStarted = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _started;
        public string Name => "fake";
        public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
            new FakeToolSource("fake").ListAsync(ct);

        public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
        {
            if (Interlocked.Increment(ref _started) == 2) _bothStarted.TrySetResult();
            await _bothStarted.Task.WaitAsync(TimeSpan.FromSeconds(5), ct);
            return arguments.GetProperty("query").GetString()!;
        }
    }

    private (HttpClient Client, WebApplicationFactory<Program> Factory) CreateClient(
        FakeInferenceEngine fake,
        IServerToolSource? source,
        Action<OpenTailStingrayServerOptions>? configure = null)
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.Configure<OpenTailStingrayServerOptions>(o =>
                {
                    o.Architecture = "qwen3coder";
                    configure?.Invoke(o);
                });
                s.AddSingleton<IInferenceEngine>(fake);
                if (source is not null) s.AddSingleton<IServerToolSource>(source);
            }));
        _factories.Add(factory);
        return (factory.CreateClient(), factory);
    }

    private static object ChatBody(bool stream = false, string[]? stingrayTools = null, object? tools = null, bool includeUsage = false) => new
    {
        model = "qwen3-coder",
        messages = new[] { new { role = "user", content = "What is the weather in Paris?" } },
        max_tokens = 64,
        stream,
        stingray_tools = stingrayTools,
        tools,
        stream_options = includeUsage ? new { include_usage = true } : null,
    };

    private static FakeInferenceEngine LookupThenAnswer(string answer) =>
        new("qwen3-coder")
        {
            Steps =
            [
                [(GenerateChunkKind.Text, LookupCall)],
                [(GenerateChunkKind.Text, answer)],
            ],
        };

    private static JsonElement ParseRoot(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement.Clone();
    }

    private static string FinalContent(JsonElement root) =>
        root.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString() ?? "";

    [Fact]
    public async Task NoOptIn_ToolsAreNotOfferedAndSourceIsNeverCalled()
    {
        var fake = new FakeInferenceEngine("qwen3-coder", [(GenerateChunkKind.Text, "It is sunny.")]);
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody());

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        Assert.Equal("It is sunny.", FinalContent(root));
        Assert.False(root.TryGetProperty("stingray_tool_trace", out _));
        Assert.Empty(source.Calls);
        Assert.Single(fake.Prompts);
        Assert.DoesNotContain("fake__lookup", fake.Prompts[0], StringComparison.Ordinal);
    }

    [Fact]
    public async Task OptIn_RunsTheServerToolAndReturnsTheFinalAnswer()
    {
        var fake = LookupThenAnswer("It is 18 C and cloudy in Paris.");
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"]));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        Assert.Equal("It is 18 C and cloudy in Paris.", FinalContent(root));
        Assert.Equal("stop", root.GetProperty("choices")[0].GetProperty("finish_reason").GetString());

        // The tool was offered on the first turn, the call reached the source with its arguments, and the result went into the next prompt.
        Assert.Equal(2, fake.Prompts.Count);
        // (The fake host renders through the ChatML fallback, which does not print tool definitions, so the offer itself is not
        // visible in the prompt; the call reaching the source below shows the name round-tripped.)
        Assert.Single(source.Calls);
        Assert.Equal("lookup", source.Calls[0].Tool);
        Assert.Contains("weather in Paris", source.Calls[0].Arguments, StringComparison.Ordinal);
        Assert.Contains(LookupResult, fake.Prompts[1], StringComparison.Ordinal);

        var trace = root.GetProperty("stingray_tool_trace");
        Assert.Equal(1, trace.GetArrayLength());
        Assert.Equal("fake__lookup", trace[0].GetProperty("name").GetString());
        Assert.Equal(LookupResult.Length, trace[0].GetProperty("result_chars").GetInt32());
        Assert.False(trace[0].TryGetProperty("error", out _));
    }

    [Fact]
    public async Task OptIn_StreamTrue_EmitsSseWithTheFinalAnswerAndDone()
    {
        var fake = LookupThenAnswer("It is 18 C and cloudy in Paris.");
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stream: true, stingrayTools: ["fake"]));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.StartsWith("text/event-stream", response.Content.Headers.ContentType?.ToString(), StringComparison.Ordinal);
        string text = await response.Content.ReadAsStringAsync();
        var frames = text.Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("data: [DONE]", frames[^1]);

        var content = new StringBuilder();
        int roleChunks = 0;
        string? finishReason = null;
        foreach (string frame in frames.Where(f => f != "data: [DONE]"))
        {
            Assert.StartsWith("data: ", frame, StringComparison.Ordinal);
            var chunk = ParseRoot(frame["data: ".Length..]).GetProperty("choices")[0];
            var delta = chunk.GetProperty("delta");
            if (delta.TryGetProperty("role", out var role) && role.GetString() == "assistant") roleChunks++;
            if (delta.TryGetProperty("content", out var piece) && piece.ValueKind == JsonValueKind.String)
                content.Append(piece.GetString());
            // Null fields are not written, so a chunk without a finish reason has no finish_reason property.
            if (chunk.TryGetProperty("finish_reason", out var finish) && finish.ValueKind == JsonValueKind.String)
                finishReason = finish.GetString();
        }
        Assert.Equal(1, roleChunks);
        Assert.Equal("It is 18 C and cloudy in Paris.", content.ToString());
        Assert.Equal("stop", finishReason);
        Assert.Single(source.Calls);
    }

    [Fact]
    public async Task MixedClientAndServerCalls_ReturnsAllWithoutExecutingServerCalls()
    {
        var fake = new FakeInferenceEngine("qwen3-coder",
        [
            (GenerateChunkKind.Text, LookupCall + "<function=get_weather><parameter=city>Tokyo</parameter></function>"),
        ]);
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source);
        var tools = new[]
        {
            new { type = "function", function = new { name = "get_weather", description = "Weather", parameters = new { type = "object" } } },
        };
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"], tools: tools));
        response.EnsureSuccessStatusCode();
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        Assert.Equal(2, root.GetProperty("choices")[0].GetProperty("message").GetProperty("tool_calls").GetArrayLength());
        Assert.Empty(source.Calls);
        Assert.Single(fake.Prompts);
    }

    [Fact]
    public async Task IndependentCalls_OverlapAndKeepModelOrder()
    {
        var fake = new FakeInferenceEngine("qwen3-coder")
        {
            Steps =
            [
                [(GenerateChunkKind.Text, LookupCall + LookupCall.Replace("Paris", "Tokyo", StringComparison.Ordinal))],
                [(GenerateChunkKind.Text, "Done.")],
            ],
        };
        var (client, _) = CreateClient(fake, new OverlappingToolSource());
        using var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"]));
        response.EnsureSuccessStatusCode();
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        var trace = root.GetProperty("stingray_tool_trace");
        Assert.Equal(2, trace.GetArrayLength());
        Assert.Contains("Paris", trace[0].GetProperty("arguments").GetString(), StringComparison.Ordinal);
        Assert.Contains("Tokyo", trace[1].GetProperty("arguments").GetString(), StringComparison.Ordinal);
        Assert.False(trace[0].TryGetProperty("error", out _));
        Assert.False(trace[1].TryGetProperty("error", out _));
        Assert.Contains("Paris", fake.Prompts[1], StringComparison.Ordinal);
        Assert.Contains("Tokyo", fake.Prompts[1], StringComparison.Ordinal);
    }

    [Fact]
    public async Task ToolThatThrows_ModelGetsAnErrorResultAndStillAnswers()
    {
        var fake = LookupThenAnswer("The lookup service is offline, so I cannot say.");
        var source = new FakeToolSource("fake", (_, _) => throw new InvalidOperationException("index is offline"));
        var (client, _) = CreateClient(fake, source);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"]));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        Assert.Equal("The lookup service is offline, so I cannot say.", FinalContent(root));
        Assert.Contains("Error: index is offline", fake.Prompts[1], StringComparison.Ordinal);
        var trace = root.GetProperty("stingray_tool_trace")[0];
        Assert.Equal("index is offline", trace.GetProperty("error").GetString());
    }

    /// <summary>A Klein edit takes minutes: until 2026-12-23 the 120-second limit ended every one that the chat asked for.</summary>
    [Theory]
    [InlineData(0, 60, "did not finish within 1 seconds")]
    [InlineData(60, 1.5, LookupResult)]
    public async Task ASlowTool_IsCutOffAtTheLimitUnlessItSaysItTakesLonger(double longest, double takes, string expected)
    {
        var fake = LookupThenAnswer("Done.");
        var source = new FakeToolSource("fake", takes: TimeSpan.FromSeconds(takes), longest: TimeSpan.FromSeconds(longest));
        var (client, _) = CreateClient(fake, source, o => o.ToolTimeoutSeconds = 1);

        using var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"]), TestContext.Current.CancellationToken);

        response.EnsureSuccessStatusCode();
        Assert.Contains(expected, fake.Prompts[1], StringComparison.Ordinal);
    }

    [Fact]
    public async Task StepLimitReached_ReturnsTheLastTurnUnchanged()
    {
        // Every turn asks for the same server tool; with a limit of two, the second turn is returned as the model produced it.
        var fake = new FakeInferenceEngine("qwen3-coder")
        {
            Steps = [[(GenerateChunkKind.Text, LookupCall)]],
        };
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source, o => o.ToolMaxSteps = 2);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"]));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        Assert.Equal("tool_calls", root.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
        Assert.Equal("fake__lookup", root.GetProperty("choices")[0].GetProperty("message").GetProperty("tool_calls")[0]
            .GetProperty("function").GetProperty("name").GetString());
        Assert.Equal(2, fake.Prompts.Count);
        Assert.Single(source.Calls);
    }

    [Fact]
    public async Task UnknownServerName_IsABadRequestNamingTheConfiguredServers()
    {
        var fake = new FakeInferenceEngine("qwen3-coder");
        var (client, _) = CreateClient(fake, new FakeToolSource("fake"));

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["nope"]));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        string body = await response.Content.ReadAsStringAsync();
        string message = ParseRoot(body).GetProperty("message").GetString() ?? "";
        Assert.Contains("'nope'", message, StringComparison.Ordinal);
        Assert.Contains("Configured servers: fake", message, StringComparison.Ordinal);
        Assert.Empty(fake.Prompts);
    }

    [Fact]
    public async Task ClientToolCall_IsReturnedToTheClientUnchanged()
    {
        var fake = new FakeInferenceEngine("qwen3-coder",
        [
            (GenerateChunkKind.Text, "<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>"),
        ]);
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source);
        var tools = new[]
        {
            new
            {
                type = "function",
                function = new
                {
                    name = "get_weather",
                    description = "Weather for a city",
                    parameters = new { type = "object", properties = new { city = new { type = "string" } } },
                },
            },
        };

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: ["fake"], tools: tools));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        var choice = root.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        Assert.Equal("get_weather", choice.GetProperty("message").GetProperty("tool_calls")[0].GetProperty("function").GetProperty("name").GetString());
        Assert.Empty(source.Calls);
        Assert.Single(fake.Prompts);
        Assert.False(root.TryGetProperty("stingray_tool_trace", out _));
    }

    [Fact]
    public async Task ServerDefault_OffersTheToolsToRequestsThatDoNotSayAndEmptyListTurnsItOff()
    {
        var fake = LookupThenAnswer("It is 18 C and cloudy in Paris.");
        var source = new FakeToolSource("fake");
        var (client, _) = CreateClient(fake, source, o => o.ServerToolsDefault = "*");

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody());
        var root = ParseRoot(await response.Content.ReadAsStringAsync());
        Assert.Equal("It is 18 C and cloudy in Paris.", FinalContent(root));
        Assert.Single(source.Calls);

        // An explicit empty list overrides the default: no tools, one plain turn.
        var offFake = new FakeInferenceEngine("qwen3-coder", [(GenerateChunkKind.Text, "No tools this time.")]);
        var offSource = new FakeToolSource("fake");
        var (offClient, _) = CreateClient(offFake, offSource, o => o.ServerToolsDefault = "*");
        var offResponse = await offClient.PostAsJsonAsync("/v1/chat/completions", ChatBody(stingrayTools: []));
        var offRoot = ParseRoot(await offResponse.Content.ReadAsStringAsync());
        Assert.Equal("No tools this time.", FinalContent(offRoot));
        Assert.Empty(offSource.Calls);
        Assert.Single(offFake.Prompts);
    }

    [Fact]
    public void ExposedName_JoinsServerAndToolAndSanitisesAndCapsLength()
    {
        Assert.Equal("fake__lookup", ServerToolRegistry.ExposedName("fake", "lookup"));
        Assert.Equal("my_server_x__tool_y", ServerToolRegistry.ExposedName("my server.x", "tool/y"));
        Assert.Equal(64, ServerToolRegistry.ExposedName(new string('s', 80), "t").Length);
    }

    [Fact]
    public void ServerToolLoop_Truncate_CutsAndMarksLongResults()
    {
        Assert.Equal("abc", OpenTail.Stingray.Server.Endpoints.ServerToolLoop.Truncate("abc", 5));
        Assert.Equal("abcde\n[truncated]", OpenTail.Stingray.Server.Endpoints.ServerToolLoop.Truncate("abcdefgh", 5));
    }
}
