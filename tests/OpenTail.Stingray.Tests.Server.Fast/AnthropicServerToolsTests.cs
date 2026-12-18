using System.Net;
using System.Net.Http.Json;
using System.Text;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Server tools on <c>/v1/messages</c> (features plan 1.3, option A): the request conversion to the OpenAI shape, the answer conversion
/// to Anthropic blocks, and the endpoint with a scripted model that calls the built-in image tool (JSON and the event stream).
/// </summary>
public sealed class AnthropicServerToolsTests : IDisposable
{
    private const string DrawCall =
        "<function=builtin__generate_image>\n<parameter=prompt>a red bicycle against a brick wall</parameter>\n" +
        "<parameter=size>512x512</parameter>\n</function>";

    // A stand-in for a PNG: the header bytes and some payload, so the base64 is easy to recognise.
    private static readonly byte[] FakePng = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4];

    private readonly List<WebApplicationFactory<Program>> _factories = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
    }

    private static JsonElement Json(string text)
    {
        using var document = JsonDocument.Parse(text);
        return document.RootElement.Clone();
    }

    /// <summary>A tool source named <c>builtin</c> whose one tool adds a picture to the running request, as the real tool does.</summary>
    private sealed class PictureStubSource : IServerToolSource
    {
        public string Name => BuiltInImageSource.SourceName;

        public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
            Task.FromResult<IReadOnlyList<ServerToolDefinition>>(
            [
                new ServerToolDefinition(BuiltInImageSource.ToolName, "Draws one picture from a text prompt.",
                    Json("{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\"},\"size\":{\"type\":\"string\"}},\"required\":[\"prompt\"]}")),
            ]);

        public Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
        {
            var collected = ImageAttachments.Current!;
            collected.Add(FakePng);
            return Task.FromResult($"image {collected.Count} generated, 512x512");
        }
    }

    private (HttpClient Client, WebApplicationFactory<Program> Factory) CreateClient(FakeInferenceEngine fake)
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.Configure<OpenTailStingrayServerOptions>(o => o.Architecture = "qwen3coder");
                s.AddSingleton<IInferenceEngine>(fake);
                s.AddSingleton<IServerToolSource>(new PictureStubSource());
            }));
        _factories.Add(factory);
        return (factory.CreateClient(), factory);
    }

    private static FakeInferenceEngine DrawThenDescribe() =>
        new("qwen3-coder")
        {
            Steps =
            [
                [(GenerateChunkKind.Text, DrawCall)],
                [(GenerateChunkKind.Text, "I drew a red bicycle against a brick wall.")],
            ],
        };

    private static object DrawBody(string[]? stingrayTools, bool stream) => new
    {
        model = "qwen3-coder",
        max_tokens = 64,
        stream,
        stingray_tools = stingrayTools,
        messages = new[] { new { role = "user", content = "Draw a red bicycle against a brick wall." } },
    };

    // ── Request conversion ─────────────────────────────────────────────────────

    [Fact]
    public void The_request_converts_to_the_openai_shape_with_tool_results_before_the_users_text()
    {
        var req = new AnthropicMessageRequest(
            Model: "m",
            Messages:
            [
                new AnthropicMessage("user", Json("[{\"type\":\"text\",\"text\":\"Look at this.\"},{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AAEC\"}}]")),
                new AnthropicMessage("assistant", Json("[{\"type\":\"text\",\"text\":\"Checking.\"},{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"lookup\",\"input\":{\"q\":\"x\"}}]")),
                new AnthropicMessage("user", Json("[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":\"found\"},{\"type\":\"text\",\"text\":\"Thanks.\"}]")),
            ],
            MaxTokens: 64,
            System: Json("\"Be brief.\""),
            Stream: null,
            Temperature: 0.5f,
            TopP: null,
            TopK: null);

        ChatCompletionRequest chat = AnthropicServerTools.ToChatRequest(req);

        Assert.Equal(["system", "user", "assistant", "tool", "user"], chat.Messages!.Select(m => m.Role).ToArray());
        Assert.Equal("Be brief.", chat.Messages![0].Content!.Value.GetString());

        JsonElement parts = chat.Messages[1].Content!.Value;
        Assert.Equal(JsonValueKind.Array, parts.ValueKind);
        Assert.Equal("text", parts[0].GetProperty("type").GetString());
        Assert.Equal("image_url", parts[1].GetProperty("type").GetString());
        Assert.Equal("data:image/png;base64,AAEC", parts[1].GetProperty("image_url").GetProperty("url").GetString());

        OaiToolCall call = Assert.Single(chat.Messages[2].ToolCalls!);
        Assert.Equal("t1", call.Id);
        Assert.Equal("lookup", call.Function!.Name);
        Assert.Equal("{\"q\":\"x\"}", call.Function.Arguments);
        Assert.Equal("Checking.", chat.Messages[2].Content!.Value.GetString());

        Assert.Equal("t1", chat.Messages[3].ToolCallId);
        Assert.Equal("found", chat.Messages[3].Content!.Value.GetString());
        Assert.Equal("Thanks.", chat.Messages[4].Content!.Value.GetString());

        Assert.Equal(64, chat.MaxTokens);
        Assert.Equal(0.5f, chat.Temperature);
        Assert.False(chat.Stream);
    }

    [Fact]
    public void A_remote_image_url_is_not_fetched_and_is_left_out_of_the_prompt()
    {
        var req = new AnthropicMessageRequest(
            Model: "m",
            Messages:
            [
                new AnthropicMessage("user", Json("[{\"type\":\"text\",\"text\":\"Look.\"},{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://example.com/a.png\"}}]")),
            ],
            MaxTokens: 8,
            System: null,
            Stream: null,
            Temperature: null,
            TopP: null,
            TopK: null);

        ChatCompletionRequest chat = AnthropicServerTools.ToChatRequest(req);

        Assert.Equal("Look.", chat.Messages![0].Content!.Value.GetString());
    }

    // ── Answer conversion ──────────────────────────────────────────────────────

    private static ChatCompletionResponse Answer(string finish, OaiToolCall[]? calls, string? reasoning = null) =>
        new("chatcmpl-abc", "chat.completion", 0, "m",
            [new CompletionChoice(0, new OaiAssistantMessage("assistant", "Here it is.", reasoning, calls), finish)],
            new ChatUsage(100, 20, 120, PromptTokensDetails: new PromptTokensDetails(30)));

    [Fact]
    public void The_answer_becomes_thinking_text_tool_use_and_image_blocks_in_that_order()
    {
        var calls = new[] { new OaiToolCall("c1", "function", new OaiToolCallFunction("lookup", "{\"q\":\"y\"}")) };
        var outcome = new ServerToolOutcome.Answer(Answer("tool_calls", calls, reasoning: "Think."), [], new ChatUsage(100, 20, 120,
            PromptTokensDetails: new PromptTokensDetails(30)), [new byte[] { 1, 2, 3 }]);

        AnthropicMessageResponse response = AnthropicServerTools.ToAnthropic(outcome);

        Assert.Equal("msg_abc", response.Id);
        Assert.Equal(["thinking", "text", "tool_use", "image"], response.Content.Select(c => c.Type).ToArray());
        Assert.Equal("Think.", response.Content[0].Thinking);
        Assert.Equal("Here it is.", response.Content[1].Text);
        Assert.Equal("c1", response.Content[2].Id);
        Assert.Equal("lookup", response.Content[2].Name);
        Assert.Equal("y", response.Content[2].Input!.Value.GetProperty("q").GetString());
        Assert.Equal("base64", response.Content[3].Source!.Type);
        Assert.Equal("image/png", response.Content[3].Source!.MediaType);
        Assert.Equal(Convert.ToBase64String(new byte[] { 1, 2, 3 }), response.Content[3].Source!.Data);
        Assert.Equal("tool_use", response.StopReason);
        Assert.Equal(70, response.Usage.InputTokens);
        Assert.Equal(20, response.Usage.OutputTokens);
        Assert.Equal(30, response.Usage.CacheReadInputTokens);
    }

    [Fact]
    public void A_cut_answer_without_tools_is_max_tokens_and_a_plain_one_is_end_turn()
    {
        var cut = AnthropicServerTools.ToAnthropic(new ServerToolOutcome.Answer(Answer("length", null), [], new ChatUsage(1, 1, 2), []));
        var plain = AnthropicServerTools.ToAnthropic(new ServerToolOutcome.Answer(Answer("stop", null), [], new ChatUsage(1, 1, 2), []));

        Assert.Equal("max_tokens", cut.StopReason);
        Assert.Equal("end_turn", plain.StopReason);
        Assert.Equal(["text"], plain.Content.Select(c => c.Type).ToArray());
    }

    // ── The endpoint ───────────────────────────────────────────────────────────

    [Fact]
    public async Task The_model_draws_and_the_json_answer_carries_the_picture_as_an_image_block()
    {
        var (client, _) = CreateClient(DrawThenDescribe());

        var response = await client.PostAsJsonAsync("/v1/messages", DrawBody(["builtin"], stream: false));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("end_turn", body.GetProperty("stop_reason").GetString());
        var blocks = body.GetProperty("content");
        Assert.Equal("text", blocks[0].GetProperty("type").GetString());
        Assert.Contains("I drew a red bicycle", blocks[0].GetProperty("text").GetString(), StringComparison.Ordinal);
        var image = blocks[1];
        Assert.Equal("image", image.GetProperty("type").GetString());
        Assert.Equal("base64", image.GetProperty("source").GetProperty("type").GetString());
        Assert.Equal("image/png", image.GetProperty("source").GetProperty("media_type").GetString());
        Assert.Equal(Convert.ToBase64String(FakePng), image.GetProperty("source").GetProperty("data").GetString());
    }

    [Fact]
    public async Task The_event_stream_sends_the_text_then_the_image_block_then_message_stop()
    {
        var (client, _) = CreateClient(DrawThenDescribe());

        var response = await client.PostAsJsonAsync("/v1/messages", DrawBody(["builtin"], stream: true));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.StartsWith("text/event-stream", response.Content.Headers.ContentType!.ToString(), StringComparison.Ordinal);
        string sse = await response.Content.ReadAsStringAsync();
        int messageStart = sse.IndexOf("event: message_start", StringComparison.Ordinal);
        int textDelta = sse.IndexOf("\"text_delta\"", StringComparison.Ordinal);
        int imageStart = sse.IndexOf("\"type\":\"image\"", StringComparison.Ordinal);
        int messageDelta = sse.IndexOf("event: message_delta", StringComparison.Ordinal);
        int messageStop = sse.IndexOf("event: message_stop", StringComparison.Ordinal);
        Assert.True(messageStart >= 0 && textDelta > messageStart && imageStart > textDelta && messageDelta > imageStart && messageStop > messageDelta,
            "the events must come in Anthropic order: start, text, image, delta, stop");
        Assert.Contains(Convert.ToBase64String(FakePng), sse[imageStart..], StringComparison.Ordinal);
        Assert.Contains("\"stop_reason\":\"end_turn\"", sse, StringComparison.Ordinal);
    }

    [Fact]
    public async Task An_unknown_server_name_is_refused_with_the_anthropic_error_shape()
    {
        var (client, _) = CreateClient(DrawThenDescribe());

        var response = await client.PostAsJsonAsync("/v1/messages", DrawBody(["nope"], stream: false));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        string text = await response.Content.ReadAsStringAsync();
        Assert.Contains("which is not configured", text, StringComparison.Ordinal);
        Assert.Contains("invalid_request_error", text, StringComparison.Ordinal);
    }
}
