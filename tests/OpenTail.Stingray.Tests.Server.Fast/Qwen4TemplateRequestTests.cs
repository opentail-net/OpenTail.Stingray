using OpenTail.Stingray.Server.Endpoints;
using System.Text.Json;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// /v1/chat/completions against a template that behaves like Qwen4's in the ways that matter here (2026-12-11): it raises
/// on a tool call whose arguments are a string, renders a prior turn's <c>reasoning_content</c> itself, puts tool results
/// back in call order by <c>tool_call_id</c> with <c>sort(attribute=...)</c>, and reads <c>reasoning_effort</c>, raising
/// when it conflicts with <c>enable_thinking</c>. The real Qwen4 template rendered byte-identical to llama.cpp's
/// /apply-template on eight requests (docs/4-performance/2026-12-10-qwen4-cpu-performance-plan.md).
/// </summary>
public sealed class Qwen4TemplateRequestTests
{
    private const string Template =
        "{%- set effort = reasoning_effort | default('high') -%}"
        + "{%- if enable_thinking == false and effort != 'off' and reasoning_effort is defined and reasoning_effort -%}{{ raise_exception('conflict') }}{%- endif -%}"
        + "{%- if enable_thinking == false -%}{%- set effort = 'off' -%}{%- endif -%}"
        + "EFFORT={{ effort }}|"
        + "{%- set order = namespace(pending=[], ids=[]) -%}"
        + "{%- for m in messages -%}"
        + "{%- if m.role == 'assistant' -%}"
        + "A[{%- if m.reasoning_content -%}R:{{ m.reasoning_content }};{%- endif -%}{{ m.content }}"
        + "{%- for c in m.tool_calls or [] -%}"
        + "{%- set order.ids = order.ids + [c.id] -%}"
        + "{%- set f = c.function if c.function is mapping else c -%}"
        + "{%- if f.arguments is not mapping -%}{{ raise_exception('arguments must be a dict') }}{%- endif -%}"
        + "CALL:{{ f.name }}{%- for k, v in f.arguments | items -%}({{ k }}={{ v }}){%- endfor -%}"
        + "{%- endfor -%}]"
        + "{%- elif m.role == 'tool' -%}"
        + "{%- set pos = namespace(p=99) -%}"
        + "{%- for id in order.ids -%}{%- if id == m.tool_call_id -%}{%- set pos.p = loop.index0 -%}{%- endif -%}{%- endfor -%}"
        + "{%- set order.pending = order.pending + [{'position': pos.p, 'content': m.content}] -%}"
        + "{%- else -%}U[{{ m.content }}]{%- endif -%}"
        + "{%- endfor -%}"
        + "{%- for p in order.pending | sort(attribute='position') -%}T[{{ p.content }}]{%- endfor -%}";

    private static (HttpClient Client, FakeInferenceEngine Fake, WebApplicationFactory<Program> Factory) Host(string template = Template)
    {
        var fake = new FakeInferenceEngine("test-model");
        var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton(new ChatTemplateRenderer("qwen4exp", new JinjaChatTemplate(template)));
            s.AddSingleton<IInferenceEngine>(fake);
        }));
        return (factory.CreateClient(), fake, factory);
    }

    private static object ToolConversation() => new object[]
    {
        new { role = "user", content = "Weather and time?" },
        new
        {
            role = "assistant",
            content = "",
            reasoning_content = "Two tools.",
            tool_calls = new object[]
            {
                new { id = "call_a", type = "function", function = new { name = "get_weather", arguments = "{\"city\": \"Paris\"}" } },
                new { id = "call_b", type = "function", function = new { name = "get_time", arguments = "{\"tz\": \"Asia/Tokyo\"}" } },
            },
        },
        new { role = "tool", tool_call_id = "call_b", content = "09:15" },
        new { role = "tool", tool_call_id = "call_a", content = "18C" },
    };

    private static Dictionary<string, object?> Body(object messages, params (string Key, object? Value)[] extra)
    {
        var body = new Dictionary<string, object?> { ["model"] = "test-model", ["messages"] = messages, ["max_tokens"] = 5, ["stream"] = false };
        foreach (var (k, v) in extra) body[k] = v;
        return body;
    }

    [Fact]
    public void Probes_DetectTheTemplatesNeeds_AndLeaveAPlainTemplateAlone()
    {
        var qwen4Like = new ChatTemplateRenderer("qwen4exp", new JinjaChatTemplate(Template));
        Assert.True(qwen4Like.ReadsReasoningContent);
        Assert.True(qwen4Like.RequiresObjectArguments);

        var plain = new ChatTemplateRenderer("qwen2", new JinjaChatTemplate(
            "{%- for m in messages -%}{{ m.content }}{%- for c in m.tool_calls or [] -%}{{ c.function.arguments }}{%- endfor -%}{%- endfor -%}"));
        Assert.False(plain.ReadsReasoningContent);
        Assert.False(plain.RequiresObjectArguments);
    }

    [Fact]
    public async Task ToolHistory_StringArgumentsBecomeObjects_ResultsGoBackInCallOrder_ReasoningIsAField()
    {
        var (client, fake, factory) = Host();
        using var _f = factory; using var _c = client;

        var response = await client.PostAsJsonAsync("/v1/chat/completions", Body(ToolConversation()));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        string prompt = fake.LastPrompt!;
        Assert.Contains("CALL:get_weather(city=Paris)CALL:get_time(tz=Asia/Tokyo)", prompt, StringComparison.Ordinal);
        Assert.Contains("T[18C]T[09:15]", prompt, StringComparison.Ordinal);
        Assert.Contains("A[R:Two tools.;", prompt, StringComparison.Ordinal);
        Assert.DoesNotContain("<think>", prompt, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Anthropic_ToolHistory_InputObjects_ResultsInCallOrder_ThinkingAsReasoning()
    {
        var (client, fake, factory) = Host();
        using var _f = factory; using var _c = client;
        var messages = new object[]
        {
            new { role = "user", content = "Weather and time?" },
            new
            {
                role = "assistant",
                content = new object[]
                {
                    new { type = "thinking", thinking = "Two tools.", signature = "" },
                    new { type = "tool_use", id = "toolu_a", name = "get_weather", input = new { city = "Paris" } },
                    new { type = "tool_use", id = "toolu_b", name = "get_time", input = new { tz = "Asia/Tokyo" } },
                },
            },
            new
            {
                role = "user",
                content = new object[]
                {
                    new { type = "tool_result", tool_use_id = "toolu_b", content = "09:15" },
                    new { type = "tool_result", tool_use_id = "toolu_a", content = "18C" },
                },
            },
        };
        var tools = new[]
        {
            new { name = "get_weather", description = "Weather", input_schema = new { type = "object" } },
            new { name = "get_time", description = "Time", input_schema = new { type = "object" } },
        };

        var response = await client.PostAsJsonAsync("/v1/messages", new Dictionary<string, object?>
        {
            ["model"] = "test-model", ["messages"] = messages, ["tools"] = tools, ["max_tokens"] = 5, ["stream"] = false,
        });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        string prompt = fake.LastPrompt!;
        Assert.Contains("CALL:get_weather(city=Paris)CALL:get_time(tz=Asia/Tokyo)", prompt, StringComparison.Ordinal);
        Assert.Contains("T[18C]T[09:15]", prompt, StringComparison.Ordinal);
        Assert.Contains("A[R:Two tools.;", prompt, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("chat_template_kwargs")]
    [InlineData("reasoning_effort")]
    public async Task ReasoningEffort_ReachesTheTemplate(string field)
    {
        var (client, fake, factory) = Host();
        using var _f = factory; using var _c = client;
        object? value = field == "chat_template_kwargs" ? new Dictionary<string, object?> { ["reasoning_effort"] = "low" } : "low";

        var response = await client.PostAsJsonAsync("/v1/chat/completions",
            Body(new[] { new { role = "user", content = "Hi" } }, (field, value)));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.StartsWith("EFFORT=low|", fake.LastPrompt!, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ReasoningEffortOff_TurnsThinkingOff_SoTheTemplateSeesNoConflict()
    {
        var (client, fake, factory) = Host();
        using var _f = factory; using var _c = client;

        var response = await client.PostAsJsonAsync("/v1/chat/completions",
            Body(new[] { new { role = "user", content = "Hi" } }, ("reasoning_effort", "off")));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.StartsWith("EFFORT=off|", fake.LastPrompt!, StringComparison.Ordinal);
    }

    [Fact]
    public void ModelSamplingDefaults_ReplaceOnlyBuiltInValues()
    {
        var md = ModelSamplingDefaults.FromMetadata(new Dictionary<string, object>
        {
            ["general.sampling.temp"] = 1.0f,
            ["general.sampling.top_k"] = 20,
            ["general.sampling.top_p"] = 0.95f,
        });
        Assert.Equal(20, md.TopK);

        var defaults = new SamplingDefaults { TopP = 0.5f }; // operator-set: kept
        string? applied = defaults.ApplyModelDefaults(md);

        Assert.Equal(20, defaults.TopK);
        Assert.Equal(0.5f, defaults.TopP);
        Assert.Equal(1f, defaults.Temperature);
        Assert.NotNull(applied);
        Assert.Contains("top_k 20", applied, StringComparison.Ordinal);

        var off = new SamplingDefaults { UseModelDefaults = false };
        Assert.Null(off.ApplyModelDefaults(md));
        Assert.Equal(0, off.TopK);
    }

    /// <summary>With no limit set anywhere, Qwen4's thinking ends early enough for an answer; anything explicit wins.</summary>
    [Theory]
    [InlineData("/v1/chat/completions", "max_tokens", 600, 300)]
    [InlineData("/v1/chat/completions", "max_tokens", 4000, 4000 - 1024)]
    [InlineData("/v1/chat/completions", "max_completion_tokens", 600, 300)]
    [InlineData("/v1/messages", "max_tokens", 600, 300)]
    [InlineData("/v1/responses", "max_output_tokens", 600, 300)]
    public async Task ThinkingLeavesRoomForTheAnswer_OnEveryRoute(string route, string lengthField, int length, int expected)
    {
        var (client, fake, factory) = Host();
        using var _ = factory;
        var body = new Dictionary<string, object?> { ["model"] = "test-model", [lengthField] = length };
        if (route == "/v1/responses") body["input"] = "Hi";
        else body["messages"] = new object[] { new { role = "user", content = "Hi" } };

        var response = await client.PostAsJsonAsync(route, body);

        Assert.True(response.IsSuccessStatusCode, await response.Content.ReadAsStringAsync());
        Assert.Equal(length, fake.LastSamplingParams!.MaxNewTokens);
        Assert.Equal(expected, fake.LastSamplingParams!.MaxThinkingTokens);
    }

    [Theory]
    [InlineData("max_thinking_tokens", 40, 40)]
    [InlineData("max_thinking_tokens", 0, 0)]       // asked for: no limit
    [InlineData("enable_thinking", false, 0)]
    public async Task ThinkingLimit_WhatTheRequestSaysWins(string field, object value, int expected)
    {
        var (client, fake, factory) = Host();
        using var _ = factory;
        await client.PostAsJsonAsync("/v1/chat/completions",
            Body(new object[] { new { role = "user", content = "Hi" } }, ("max_tokens", 600), (field, value)));
        Assert.Equal(expected, fake.LastSamplingParams!.MaxThinkingTokens);
    }

    [Theory]
    [InlineData(true, 0, 4096 - 1024)]      // the server's own reply length for thinking, 4096
    [InlineData(true, 50, 50)]
    [InlineData(false, 0, 0)]
    public void ThinkingLimit_TheOperatorsSettingWinsOverTheDefault(bool keepRoom, int configured, int expected)
    {
        var options = new OpenTailStingrayServerOptions();
        options.Sampling.KeepAnswerRoom = keepRoom;
        options.Sampling.MaxThinkingTokens = configured;
        Assert.Equal(expected, SamplingParamsBuilder.Build(options, keepAnswerRoom: true).MaxThinkingTokens);
        Assert.Equal(configured, SamplingParamsBuilder.Build(options).MaxThinkingTokens); // another model family
    }

    [Fact]
    public void ReplyLength_IsLongerForThinking_UnlessTheOperatorOrTheRequestSetsIt()
    {
        var options = new OpenTailStingrayServerOptions();
        Assert.Equal(4096, SamplingParamsBuilder.Build(options, keepAnswerRoom: true).MaxNewTokens);
        Assert.Equal(512, SamplingParamsBuilder.Build(options, keepAnswerRoom: true, thinkingDisabled: true).MaxNewTokens);
        Assert.Equal(512, SamplingParamsBuilder.Build(options).MaxNewTokens); // another model family
        Assert.Equal(90, SamplingParamsBuilder.Build(options, maxTokens: 90, keepAnswerRoom: true).MaxNewTokens);

        options.Sampling.MaxNewTokens = 512; // configured, although to the built-in value
        Assert.Equal(512, SamplingParamsBuilder.Build(options, keepAnswerRoom: true).MaxNewTokens);
    }
}
