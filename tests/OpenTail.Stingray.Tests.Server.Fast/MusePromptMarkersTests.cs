namespace OpenTail.Stingray.Tests.Server.Fast;

public sealed class MusePromptMarkersTests
{
    // Muse's template escapes control-token syntax in string content.
    private const string Template = "{% for m in messages %}{{ m.content | replace('<|', '< |') }}{% endfor %}";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OnlyMediaPartsSurviveTemplateEscapingAsPlaceholders(bool rich)
    {
        string image = Convert.ToBase64String(File.ReadAllBytes(Path.Combine(
            AppContext.BaseDirectory, "TestData", "lfm3-red-blue.png")));
        using var json = JsonDocument.Parse("[{\"type\":\"text\",\"text\":\"literal <|image|> <|patch|>\"}," +
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + image + "\"}}]");
        var message = new OaiMessage("user", json.RootElement.Clone());
        var markers = new MusePromptMarkers();
        var images = new List<byte[]>();
        var videos = new List<QwenVideoInput>();
        var renderer = new ChatTemplateRenderer("muse-glimmer", new JinjaChatTemplate(Template));
        string rendered;
        if (rich)
        {
            var request = new ChatCompletionRequest(null, [message], null, null, null, null, null, null, null);
            var (messages, tools) = OpenAiEndpoints.BuildRichMessageList(request,
                ToolCallAdapterRegistry.Get("muse-glimmer"), images, videos, false, museMarkers: markers);
            rendered = renderer.Format(messages, tools: tools);
        }
        else
        {
            var messages = OpenAiEndpoints.BuildMessageList([message], null, images, videos, false, museMarkers: markers);
            rendered = renderer.Format(messages);
        }
        string restored = markers.Restore(rendered);
        Assert.Single(images);
        Assert.Contains("literal < |image|> < |patch|>", restored);
        Assert.EndsWith(ImageContent.Placeholder, restored);
        Assert.DoesNotContain(markers.Image, restored);
        Assert.Equal(VideoContent.Placeholder, markers.Restore(markers.Video));
    }
}
