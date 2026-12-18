using System.Text;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Plan 1.5: the server tool loop with a scripted model that calls the built-in image tool. The picture stub stands in for
/// <see cref="BuiltInImageSource"/> (which needs a real image model), so this checks what the loop does with a picture: the model
/// reads a short text result, and the picture goes into the answer as base64, never into the model's prompt.
/// </summary>
public sealed class BuiltInImageLoopTests : IDisposable
{
    // The qwen3coder adapter's call form, naming the server tool as <server>__<tool>: builtin__generate_image.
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

    /// <summary>A tool source named <c>builtin</c> whose one tool adds a picture to the running request, as the real tool does.</summary>
    private sealed class PictureStubSource : IServerToolSource
    {
        public string Name => BuiltInImageSource.SourceName;
        public List<(string Tool, string Arguments)> Calls { get; } = [];

        public Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct) =>
            Task.FromResult<IReadOnlyList<ServerToolDefinition>>(
            [
                new ServerToolDefinition(BuiltInImageSource.ToolName, "Draws one picture from a text prompt.",
                    JsonSerializer.SerializeToElement(new
                    {
                        type = "object",
                        properties = new { prompt = new { type = "string" }, size = new { type = "string" } },
                        required = new[] { "prompt" },
                    })),
            ]);

        public Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
        {
            Calls.Add((tool, arguments.GetRawText()));
            var collected = ImageAttachments.Current!;
            collected.Add(FakePng);
            return Task.FromResult($"image {collected.Count} generated, 512x512");
        }
    }

    private (HttpClient Client, WebApplicationFactory<Program> Factory) CreateClient(FakeInferenceEngine fake, PictureStubSource source)
    {
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.Configure<OpenTailStingrayServerOptions>(o => o.Architecture = "qwen3coder");
                s.AddSingleton<IInferenceEngine>(fake);
                s.AddSingleton<IServerToolSource>(source);
            }));
        _factories.Add(factory);
        return (factory.CreateClient(), factory);
    }

    private static object ChatBody(string[]? stingrayTools) => new
    {
        model = "qwen3-coder",
        messages = new[] { new { role = "user", content = "Draw a red bicycle against a brick wall." } },
        max_tokens = 64,
        stream = false,
        stingray_tools = stingrayTools,
    };

    private static FakeInferenceEngine DrawThenDescribe() =>
        new("qwen3-coder")
        {
            Steps =
            [
                [(GenerateChunkKind.Text, DrawCall)],
                [(GenerateChunkKind.Text, "I drew a red bicycle against a brick wall.")],
            ],
        };

    [Fact]
    public async Task The_model_draws_and_the_answer_carries_the_picture_while_the_model_reads_only_the_short_result()
    {
        var fake = DrawThenDescribe();
        var source = new PictureStubSource();
        var (client, _) = CreateClient(fake, source);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(["builtin"]));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        var root = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement;
        // The assistant message carries the text part and the picture as an OpenAI image_url part (features plan 1.3).
        var content = root.GetProperty("choices")[0].GetProperty("message").GetProperty("content");
        Assert.Equal(JsonValueKind.Array, content.ValueKind);
        Assert.Equal("text", content[0].GetProperty("type").GetString());
        Assert.Equal("I drew a red bicycle against a brick wall.", content[0].GetProperty("text").GetString());
        Assert.Equal("image_url", content[1].GetProperty("type").GetString());
        Assert.Equal("data:image/png;base64," + Convert.ToBase64String(FakePng),
            content[1].GetProperty("image_url").GetProperty("url").GetString());

        // The tool ran once, with the arguments the model gave.
        var call = Assert.Single(source.Calls);
        Assert.Equal("generate_image", call.Tool);
        Assert.Contains("a red bicycle against a brick wall", call.Arguments, StringComparison.Ordinal);

        // The picture is in the answer, as base64 PNG.
        var pictures = root.GetProperty("stingray_images");
        Assert.Equal(1, pictures.GetArrayLength());
        Assert.Equal("image/png", pictures[0].GetProperty("mime_type").GetString());
        Assert.Equal(Convert.ToBase64String(FakePng), pictures[0].GetProperty("base64").GetString());

        // The model's second prompt carries the short text result, and never the picture's bytes.
        Assert.Equal(2, fake.Prompts.Count);
        Assert.Contains("image 1 generated, 512x512", fake.Prompts[1], StringComparison.Ordinal);
        Assert.DoesNotContain(Convert.ToBase64String(FakePng), fake.Prompts[1], StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_streamed_answer_sends_the_picture_as_a_stingray_image_event_after_the_text()
    {
        var fake = DrawThenDescribe();
        var source = new PictureStubSource();
        var (client, _) = CreateClient(fake, source);
        var body = new
        {
            model = "qwen3-coder",
            messages = new[] { new { role = "user", content = "Draw a red bicycle against a brick wall." } },
            max_tokens = 64,
            stream = true,
            stingray_tools = new[] { "builtin" },
        };

        var response = await client.PostAsJsonAsync("/v1/chat/completions", body);

        var sse = await response.Content.ReadAsStringAsync();
        int text = sse.IndexOf("I drew a red bicycle", StringComparison.Ordinal);
        int picture = sse.IndexOf("event: stingray_image", StringComparison.Ordinal);
        Assert.True(text >= 0 && picture > text, "the picture event must follow the text that announces it");
        Assert.Contains(Convert.ToBase64String(FakePng), sse[picture..], StringComparison.Ordinal);
        Assert.EndsWith("data: [DONE]\n\n", sse, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Without_the_opt_in_the_tool_is_not_offered_and_no_picture_is_made()
    {
        var fake = new FakeInferenceEngine("qwen3-coder", [(GenerateChunkKind.Text, "Sorry, I cannot draw.")]);
        var source = new PictureStubSource();
        var (client, _) = CreateClient(fake, source);

        var response = await client.PostAsJsonAsync("/v1/chat/completions", ChatBody(null));

        var root = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement;
        Assert.False(root.TryGetProperty("stingray_images", out _));
        Assert.Empty(source.Calls);
        Assert.Single(fake.Prompts);
        Assert.DoesNotContain("builtin__generate_image", fake.Prompts[0], StringComparison.Ordinal);
    }
}
