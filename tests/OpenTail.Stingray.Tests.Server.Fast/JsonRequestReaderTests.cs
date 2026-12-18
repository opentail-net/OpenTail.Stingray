using System.Net;
using System.Net.Http.Headers;
using System.Text;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// A JSON request body with text must be UTF-8, and a body that is not (Windows PowerShell 5.1 sends Latin-1 for a string
/// body) is refused with a message that names the encoding, not a message about one value. Every case here is refused or
/// answered before any model work, so no model is needed.
/// </summary>
public sealed class JsonRequestReaderTests
{
    private const string LatinJson = "{\"name\":\"bad name!\",\"messages\":[{\"role\":\"user\",\"content\":\"café\"}]}";

    private static ByteArrayContent Body(byte[] bytes, string contentType)
    {
        var content = new ByteArrayContent(bytes);
        content.Headers.ContentType = MediaTypeHeaderValue.Parse(contentType);
        return content;
    }

    [Fact]
    public async Task A_save_body_in_Latin1_is_refused_and_the_message_names_the_encoding()
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();

        var response = await client.PostAsync("/v1/caches",
            Body(Encoding.Latin1.GetBytes(LatinJson), "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        string text = await response.Content.ReadAsStringAsync();
        Assert.Contains("not valid UTF-8", text, StringComparison.Ordinal);
        Assert.DoesNotContain("could not be converted", text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_chat_body_in_Latin1_is_refused_before_any_model_work()
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();

        var response = await client.PostAsync("/v1/chat/completions",
            Body(Encoding.Latin1.GetBytes(LatinJson), "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("not valid UTF-8", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_save_body_in_UTF8_with_non_ASCII_text_is_read_and_fails_only_on_its_name()
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();

        var response = await client.PostAsync("/v1/caches",
            Body(Encoding.UTF8.GetBytes(LatinJson), "application/json; charset=utf-8"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        string text = await response.Content.ReadAsStringAsync();
        Assert.Contains("name must be 1 to 64 characters", text, StringComparison.Ordinal);
        Assert.DoesNotContain("not valid UTF-8", text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task A_body_that_declares_UTF16_is_read_as_UTF16_and_not_checked_as_UTF8()
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();
        byte[] utf16 = [.. Encoding.Unicode.GetPreamble(), .. Encoding.Unicode.GetBytes(LatinJson)];

        var response = await client.PostAsync("/v1/caches", Body(utf16, "application/json; charset=utf-16"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        string text = await response.Content.ReadAsStringAsync();
        Assert.Contains("name must be 1 to 64 characters", text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task An_empty_body_is_still_a_bad_request_about_the_missing_fields()
    {
        using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();

        var response = await client.PostAsync("/v1/caches", Body([], "application/json"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("name must be 1 to 64 characters", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData("application/json", false)]
    [InlineData("application/json; charset=utf-8", false)]
    [InlineData("application/json; charset=\"UTF8\"", false)]
    [InlineData("application/json; charset=utf-16", true)]
    [InlineData("application/json; charset=latin1", true)]
    public void A_declared_charset_other_than_UTF8_is_recognised(string? contentType, bool expected) =>
        Assert.Equal(expected, JsonRequestReader.DeclaresOtherCharset(contentType));
}
