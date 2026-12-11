using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// The StreamToolArguments option: a Qwen XML tool call's arguments reach the client while the model writes them
/// (llama-server does this; we sent each call whole once complete, so a long file write showed nothing until the end).
/// Also the reused-prompt counts in usage (<c>prompt_tokens_details.cached_tokens</c>, <c>cache_read_input_tokens</c>).
/// </summary>
public sealed class StreamedToolArgumentsTests : IDisposable
{
    private readonly List<WebApplicationFactory<Program>> _factories = new();

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
    }

    private HttpClient CreateClient(FakeInferenceEngine fake, bool streamToolArguments = true)
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.Configure<OpenTailStingrayServerOptions>(o =>
                {
                    o.Architecture = "qwen4exp";
                    o.StreamToolArguments = streamToolArguments;
                });
                s.AddSingleton<IInferenceEngine>(fake);
            }));
        _factories.Add(factory);
        return factory.CreateClient();
    }

    /// <summary>A write_file call cut into small pieces, as tokens arrive.</summary>
    private static (GenerateChunkKind, string)[] Pieces(string text, int size = 5)
    {
        var list = new List<(GenerateChunkKind, string)>();
        for (int i = 0; i < text.Length; i += size)
            list.Add((GenerateChunkKind.Text, text.Substring(i, Math.Min(size, text.Length - i))));
        return list.ToArray();
    }

    private const string WriteCall =
        "<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n<parameter=content>\n" +
        "def main():\n    print(\"hello\")\n\nmain()\n</parameter>\n<parameter=mode>\n420\n</parameter>\n</function>\n</tool_call>";

    private const string WriteArguments = """{"path":"src/app.py","content":"def main():\n    print(\"hello\")\n\nmain()","mode":420}""";

    private static readonly object WriteParameters = new
    {
        type = "object",
        properties = new
        {
            path = new { type = "string" },
            content = new { type = "string" },
            mode = new { type = "integer" },
        },
        required = new[] { "path", "content" },
    };

    private static object OpenAiRequest(bool stream = true, bool includeUsage = false) => new
    {
        model = "test-model",
        messages = new[] { new { role = "user", content = "Write it" } },
        max_tokens = 200,
        stream,
        stream_options = includeUsage ? new { include_usage = true } : null,
        tools = new[] { new { type = "function", function = new { name = "write_file", description = "w", parameters = WriteParameters } } },
    };

    private static object AnthropicRequest(bool stream = true) => new
    {
        model = "test-model",
        messages = new[] { new { role = "user", content = "Write it" } },
        max_tokens = 200,
        stream,
        tools = new[] { new { name = "write_file", description = "w", input_schema = WriteParameters } },
    };

    private static List<JsonElement> DataEvents(string body) =>
        body.Split('\n')
            .Where(l => l.StartsWith("data: {", StringComparison.Ordinal))
            .Select(l => JsonDocument.Parse(l["data: ".Length..]).RootElement.Clone())
            .ToList();

    private static List<JsonElement> ToolCallDeltas(string body) =>
        DataEvents(body)
            .Where(e => e.TryGetProperty("choices", out var c) && c.GetArrayLength() > 0
                && c[0].GetProperty("delta").TryGetProperty("tool_calls", out _))
            .Select(e => e.GetProperty("choices")[0].GetProperty("delta").GetProperty("tool_calls")[0])
            .ToList();

    [Fact]
    public async Task OpenAi_ArgumentsArriveInPieces_AndAddUpToTheParsedCall()
    {
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces(WriteCall)));
        var response = await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest());
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        string body = await response.Content.ReadAsStringAsync();

        var deltas = ToolCallDeltas(body);
        Assert.True(deltas.Count > 3, $"expected the arguments in several pieces, got {deltas.Count} deltas");
        var first = deltas[0];
        Assert.StartsWith("call_", first.GetProperty("id").GetString());
        Assert.Equal("write_file", first.GetProperty("function").GetProperty("name").GetString());
        Assert.Equal("", first.GetProperty("function").GetProperty("arguments").GetString());
        Assert.All(deltas.Skip(1), d =>
        {
            Assert.Equal(0, d.GetProperty("index").GetInt32());
            Assert.False(d.TryGetProperty("id", out _));
            Assert.False(d.GetProperty("function").TryGetProperty("name", out _));
        });

        var sb = new StringBuilder();
        foreach (var d in deltas) sb.Append(d.GetProperty("function").GetProperty("arguments").GetString());
        Assert.Equal(WriteArguments, sb.ToString());
        Assert.Contains("\"finish_reason\":\"tool_calls\"", body, StringComparison.Ordinal);
        Assert.DoesNotContain("invalid_tool_call", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task OpenAi_OptionOff_SendsTheCallWhole()
    {
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces(WriteCall)), streamToolArguments: false);
        string body = await (await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest())).Content.ReadAsStringAsync();
        var delta = Assert.Single(ToolCallDeltas(body));
        Assert.Equal(WriteArguments, delta.GetProperty("function").GetProperty("arguments").GetString());
    }

    [Fact]
    public async Task OpenAi_InvalidStreamedCall_EndsWithTheErrorEvent()
    {
        // "content" is required and never written: the call has started when this is found out.
        const string call = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces(call)));
        string body = await (await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest())).Content.ReadAsStringAsync();

        Assert.NotEmpty(ToolCallDeltas(body));
        Assert.Contains("invalid_tool_call", body, StringComparison.Ordinal);
        Assert.Contains("content", body[body.IndexOf("invalid_tool_call", StringComparison.Ordinal)..], StringComparison.Ordinal);
    }

    [Fact]
    public async Task OpenAi_UndeclaredTool_IsNotStarted_OnlyReported()
    {
        const string call = "<tool_call>\n<function=delete_everything>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>";
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces(call)));
        string body = await (await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest())).Content.ReadAsStringAsync();

        Assert.Empty(ToolCallDeltas(body));
        Assert.Contains("invalid_tool_call", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Anthropic_InputJsonDeltasArriveInPieces_AndAddUpToTheParsedCall()
    {
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces("Writing it.\n" + WriteCall)));
        var response = await client.PostAsJsonAsync("/v1/messages", AnthropicRequest());
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        string body = await response.Content.ReadAsStringAsync();
        var events = DataEvents(body);

        var start = events.Single(e => e.GetProperty("type").GetString() == "content_block_start"
            && e.GetProperty("content_block").GetProperty("type").GetString() == "tool_use");
        int index = start.GetProperty("index").GetInt32();
        Assert.Equal("write_file", start.GetProperty("content_block").GetProperty("name").GetString());

        var parts = events.Where(e => e.GetProperty("type").GetString() == "content_block_delta"
                && e.GetProperty("delta").GetProperty("type").GetString() == "input_json_delta")
            .Select(e => (Index: e.GetProperty("index").GetInt32(), Json: e.GetProperty("delta").GetProperty("partial_json").GetString()))
            .ToList();
        Assert.True(parts.Count > 3, $"expected several input_json_delta events, got {parts.Count}");
        Assert.All(parts, p => Assert.Equal(index, p.Index));
        Assert.Equal(WriteArguments, string.Concat(parts.Select(p => p.Json)));

        // The text block closed before the tool block opened, and the tool block was closed.
        int textStop = events.FindIndex(e => e.GetProperty("type").GetString() == "content_block_stop" && e.GetProperty("index").GetInt32() == 0);
        int toolStart = events.IndexOf(start);
        Assert.InRange(textStop, 0, toolStart - 1);
        Assert.Contains(events, e => e.GetProperty("type").GetString() == "content_block_stop" && e.GetProperty("index").GetInt32() == index);
        Assert.Contains("\"stop_reason\":\"tool_use\"", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Anthropic_StreamEndingInsideTheCall_ClosesTheToolBlock()
    {
        string cut = WriteCall[..WriteCall.IndexOf("main()\n</parameter>", StringComparison.Ordinal)];
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces(cut)) { TruncatedByMaxTokens = true });
        string body = await (await client.PostAsJsonAsync("/v1/messages", AnthropicRequest())).Content.ReadAsStringAsync();
        var events = DataEvents(body);

        var start = events.Single(e => e.GetProperty("type").GetString() == "content_block_start"
            && e.GetProperty("content_block").GetProperty("type").GetString() == "tool_use");
        int index = start.GetProperty("index").GetInt32();
        Assert.Contains(events, e => e.GetProperty("type").GetString() == "content_block_stop" && e.GetProperty("index").GetInt32() == index);
        Assert.Contains("\"stop_reason\":\"max_tokens\"", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task OpenAi_StreamEndingInsideTheCall_ReportsLength()
    {
        string cut = WriteCall[..WriteCall.IndexOf("main()\n</parameter>", StringComparison.Ordinal)];
        var client = CreateClient(new FakeInferenceEngine("test-model", Pieces(cut)) { TruncatedByMaxTokens = true });
        string body = await (await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest())).Content.ReadAsStringAsync();
        Assert.NotEmpty(ToolCallDeltas(body));
        Assert.Contains("\"finish_reason\":\"length\"", body, StringComparison.Ordinal);
    }

    // ── reused prompt tokens in usage ──────────────────────────────────────────

    private static FakeInferenceEngine WithStats() =>
        new("test-model", [(GenerateChunkKind.Text, "Hi")])
        {
            PromptTokens = 42,
            Stats = new GenerationStats(PromptTokens: 42, ReusedTokens: 30, OutputTokens: 1, EncodeMs: 0, PrefillMs: 1, FirstTokenMs: 1, TotalMs: 2),
        };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OpenAi_Usage_ReportsCachedTokens(bool stream)
    {
        var client = CreateClient(WithStats());
        string body = await (await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest(stream, includeUsage: stream))).Content.ReadAsStringAsync();
        var usage = stream
            ? DataEvents(body).Single(e => e.TryGetProperty("usage", out var u) && u.ValueKind == JsonValueKind.Object).GetProperty("usage")
            : JsonDocument.Parse(body).RootElement.GetProperty("usage");
        Assert.Equal(42, usage.GetProperty("prompt_tokens").GetInt32());
        Assert.Equal(30, usage.GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32());
    }

    [Fact]
    public async Task OpenAi_Usage_WithoutEngineStats_HasNoPromptTokensDetails()
    {
        var client = CreateClient(new FakeInferenceEngine("test-model", [(GenerateChunkKind.Text, "Hi")]) { PromptTokens = 5 });
        string body = await (await client.PostAsJsonAsync("/v1/chat/completions", OpenAiRequest(stream: false))).Content.ReadAsStringAsync();
        Assert.False(JsonDocument.Parse(body).RootElement.GetProperty("usage").TryGetProperty("prompt_tokens_details", out _));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Anthropic_Usage_SplitsCacheReadsFromInputTokens(bool stream)
    {
        var client = CreateClient(WithStats());
        string body = await (await client.PostAsJsonAsync("/v1/messages", AnthropicRequest(stream))).Content.ReadAsStringAsync();
        var usage = stream
            ? DataEvents(body).Single(e => e.GetProperty("type").GetString() == "message_delta").GetProperty("usage")
            : JsonDocument.Parse(body).RootElement.GetProperty("usage");
        // As in Anthropic's API, input_tokens + cache_read_input_tokens is the whole prompt.
        Assert.Equal(12, usage.GetProperty("input_tokens").GetInt32());
        Assert.Equal(30, usage.GetProperty("cache_read_input_tokens").GetInt32());
    }
}
