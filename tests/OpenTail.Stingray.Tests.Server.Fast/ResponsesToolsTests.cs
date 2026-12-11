using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using OpenTail.Stingray.Engine;
using OpenTail.Stingray.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Function tools on /v1/responses (2026-12-11; the endpoint refused tools before): input function_call and
/// function_call_output items reach the chat template, and a call comes back as a function_call output item with its
/// arguments typed by the schema, streamed or not.
/// </summary>
public sealed class ResponsesToolsTests : IDisposable
{
    private readonly List<WebApplicationFactory<Program>> _factories = new();

    public void Dispose()
    {
        foreach (var f in _factories) f.Dispose();
    }

    private (HttpClient Client, FakeInferenceEngine Fake) Create((GenerateChunkKind, string)[] script)
    {
        var fake = new FakeInferenceEngine("test-model", script) { PromptTokens = 20 };
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.Configure<OpenTailStingrayServerOptions>(o => o.Architecture = "qwen4exp");
            s.AddSingleton<IInferenceEngine>(fake);
        }));
        _factories.Add(factory);
        return (factory.CreateClient(), fake);
    }

    private static readonly (GenerateChunkKind, string)[] WeatherCall =
    [
        (GenerateChunkKind.Text, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"),
        (GenerateChunkKind.Text, "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"),
    ];

    private static object Tools => new[]
    {
        new { type = "function", name = "get_weather", description = "Weather", parameters = new
        {
            type = "object",
            properties = new { city = new { type = "string" }, days = new { type = "integer" } },
            required = new[] { "city" },
        } },
    };

    [Fact]
    public async Task ToolCall_ComesBack_AsAFunctionCallItem_WithTypedArguments()
    {
        var (client, _) = Create(WeatherCall);
        var response = await client.PostAsJsonAsync("/v1/responses", new { model = "test-model", input = "Weather in Paris?", tools = Tools });
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        var call = doc.RootElement.GetProperty("output").EnumerateArray().Single(i => i.GetProperty("type").GetString() == "function_call");
        Assert.Equal("get_weather", call.GetProperty("name").GetString());
        Assert.StartsWith("call_", call.GetProperty("call_id").GetString());
        Assert.Equal("""{"city":"Paris","days":3}""", call.GetProperty("arguments").GetString());
    }

    [Fact]
    public async Task FunctionCallItems_InTheInput_ReachThePrompt()
    {
        var (client, fake) = Create([(GenerateChunkKind.Text, "It is sunny in Paris.")]);
        var input = new object[]
        {
            new { role = "user", content = "Weather in Paris?" },
            new { type = "function_call", call_id = "call_1", name = "get_weather", arguments = """{"city":"Paris"}""" },
            new { type = "function_call_output", call_id = "call_1", output = "SUNNY-22C" },
        };
        var response = await client.PostAsJsonAsync("/v1/responses", new { model = "test-model", input, tools = Tools });
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        // The tool output reaches the prompt as a tool turn. (The fake host has no Jinja template; its fallback rendering
        // does not print tool definitions or past calls, so those are checked live against the model's own template.)
        Assert.Contains("SUNNY-22C", fake.LastPrompt);
        using var doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
        var message = doc.RootElement.GetProperty("output").EnumerateArray().Single();
        Assert.Equal("message", message.GetProperty("type").GetString());
        Assert.Equal("It is sunny in Paris.", message.GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task Streaming_SendsTheFunctionCallEvents()
    {
        var (client, _) = Create(WeatherCall);
        var response = await client.PostAsJsonAsync("/v1/responses", new { model = "test-model", input = "Weather?", tools = Tools, stream = true });
        string body = await response.Content.ReadAsStringAsync();
        Assert.Contains("event: response.function_call_arguments.done", body);
        Assert.Contains("\\u0022days\\u0022:3", body.Replace("\\\"", "\\u0022"));
        Assert.Contains("event: response.completed", body);
    }

    [Theory]
    [InlineData("""{"model":"test-model","input":"hi","tools":[{"type":"web_search"}]}""", "function tools")]
    [InlineData("""{"model":"test-model","input":"hi","tools":[{"type":"function","name":"f"}],"tool_choice":"required"}""", "tool_choice")]
    [InlineData("""{"model":"test-model","input":"hi","reasoning":"high"}""", "reasoning")]
    public async Task Unsupported_Shapes_Are400(string body, string mentions)
    {
        var (client, _) = Create([(GenerateChunkKind.Text, "x")]);
        using var content = new StringContent(body, System.Text.Encoding.UTF8, "application/json");
        var response = await client.PostAsync("/v1/responses", content);
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains(mentions, await response.Content.ReadAsStringAsync());
    }
}
