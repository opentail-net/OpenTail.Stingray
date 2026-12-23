using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// A generation that fails is reported as one on every route: with a status when the answer has not started, else with an error event
/// and no sign of a finished answer. Until 2026-12-23 a failed stream ended like a complete one.
/// </summary>
public sealed class GenerationFailureTests
{
    private static async Task<(HttpResponseMessage Response, string Body)> PostAsync(string route, bool stream, Exception failure)
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
            s.AddSingleton<IInferenceEngine>(new FakeInferenceEngine("m", [(GenerateChunkKind.Text, "Half an ans")]) { Failure = failure })));
        using var client = factory.CreateClient();
        string body = route == "/v1/responses"
            ? $$"""{"model":"m","input":"hi","stream":{{(stream ? "true" : "false")}}}"""
            : $$"""{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"stream":{{(stream ? "true" : "false")}}}""";
        var response = await client.PostAsync(route, new StringContent(body, Encoding.UTF8, "application/json"), TestContext.Current.CancellationToken);
        return (response, await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData("/v1/chat/completions", "\"finish_reason\":\"stop\"")]
    [InlineData("/v1/messages", "end_turn")]
    [InlineData("/v1/responses", "response.completed")]
    public async Task AStreamThatFails_SendsItsTextAndAnError_NotAFinishedAnswer(string route, string finished)
    {
        var (response, body) = await PostAsync(route, stream: true, new InvalidDataException("the tensor is cut off"));

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        // The text may come in pieces: the end is held back while it could still start a tool call.
        string text = string.Concat(Regex.Matches(body, "\"(?:text|content|delta)\":\"([^\"]*)\"").Select(m => m.Groups[1].Value));
        Assert.Contains("Half an ans", text, StringComparison.Ordinal);
        Assert.Contains("the tensor is cut off", body, StringComparison.Ordinal);
        Assert.Contains("internal_error", body, StringComparison.Ordinal);
        Assert.DoesNotContain(finished, body, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("/v1/chat/completions")]
    [InlineData("/v1/messages")]
    [InlineData("/v1/responses")]
    public async Task WithoutStreaming_AFailureIs500_AndAFullQueueIs429WithRetryAfter(string route)
    {
        var (failed, failedBody) = await PostAsync(route, stream: false, new InvalidDataException("the tensor is cut off"));
        Assert.Equal(HttpStatusCode.InternalServerError, failed.StatusCode);
        Assert.Contains("the tensor is cut off", failedBody, StringComparison.Ordinal);

        var (busy, busyBody) = await PostAsync(route, stream: false, new EngineQueueFullException("m", 4));
        Assert.Equal(HttpStatusCode.TooManyRequests, busy.StatusCode);
        Assert.Contains("rate_limit_error", busyBody, StringComparison.Ordinal);
        Assert.NotNull(busy.Headers.RetryAfter);
    }
}
