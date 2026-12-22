using System.Net.Http.Headers;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>What the voice route remembers between turns, and what an interrupted answer leaves behind.</summary>
public sealed class VoiceConversationTests
{
    private sealed class Voices : IVoiceEngines
    {
        /// <summary>When set, speaking this sentence waits: the test closes the request meanwhile.</summary>
        public string? HoldAt { get; init; }
        public ManualResetEventSlim Release { get; } = new();

        public string Transcribe(float[] samples, int sampleRate) => throw new InvalidOperationException("these tests type their questions");

        public IReadOnlyList<string> InstalledVoices { get; init; } = ["af_heart"];
        public VoiceClip Speak(string text, string voice)
        {
            if (text == HoldAt) Release.Wait(TimeSpan.FromSeconds(20));
            return new VoiceClip([1, 2, 3], 0.5);
        }
    }

    private static WebApplicationFactory<Program> Server(FakeInferenceEngine engine, IVoiceEngines voices) =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(engine);
            s.AddSingleton(voices);
        }));

    private static HttpRequestMessage Ask(string text, string? conversation, bool stream = false, string? key = null)
    {
        var form = new MultipartFormDataContent { { new StringContent(text), "text" }, { new StringContent(stream ? "true" : "false"), "stream" } };
        if (conversation is not null) form.Add(new StringContent(conversation), "conversation_id");
        var request = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/chat") { Content = form };
        if (key is not null) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        return request;
    }

    private static FakeInferenceEngine Replies(params string[] replies) =>
        new("test-model") { Steps = [.. replies.Select(r => new[] { (GenerateChunkKind.Text, r) })] };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AFollowUp_SeesTheEarlierTurn_AndOtherConversationsAndCallersDoNot(bool stream)
    {
        var engine = Replies("Paris is the capital.", "About two million.", "x", "y", "z");
        using var factory = Server(engine, new Voices());
        using var client = factory.CreateClient();

        async Task Turn(string text, string? conversation, string? key = null)
        {
            using var response = await client.SendAsync(Ask(text, conversation, stream, key));
            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            await response.Content.ReadAsStringAsync();
        }
        await Turn("capital of France?", "a", "key-1");
        await Turn("how many people?", "a", "key-1");
        await Turn("other conversation", "b", "key-1");
        await Turn("other caller", "a", "key-2");
        await Turn("no conversation", null, "key-1");

        string followUp = engine.Prompts[1];
        int question = followUp.IndexOf("capital of France?", StringComparison.Ordinal), answer = followUp.IndexOf("Paris is the capital.", StringComparison.Ordinal);
        Assert.True(question >= 0 && answer > question && followUp.IndexOf("how many people?", StringComparison.Ordinal) > answer, followUp);
        foreach (string prompt in engine.Prompts.Skip(2)) Assert.DoesNotContain("Paris", prompt);
    }

    [Fact]
    public async Task AnInterruptedAnswer_StopsAndIsRememberedAsFarAsItWasSent()
    {
        var engine = Replies("First part. Second part. Third part.", "Next answer.");
        var voices = new Voices { HoldAt = "Second part." };
        using var factory = Server(engine, voices);
        using var client = factory.CreateClient();

        using (var response = await client.SendAsync(Ask("tell me", "a", stream: true), HttpCompletionOption.ResponseHeadersRead))
        {
            using var reader = new StreamReader(await response.Content.ReadAsStreamAsync());
            while (await reader.ReadLineAsync() is { } line && !line.Contains("First part.", StringComparison.Ordinal)) { }
        } // the listener talks over the answer: the request is closed

        // The next question waits for the interrupted turn to end instead of missing it.
        var next = client.SendAsync(Ask("and then?", "a"));
        await Task.Delay(200);
        Assert.False(next.IsCompleted);
        voices.Release.Set();
        using var answered = await next;
        Assert.Equal(HttpStatusCode.OK, answered.StatusCode);

        string prompt = engine.Prompts[1];
        Assert.Contains("First part.", prompt);
        Assert.DoesNotContain("Third part.", prompt);
        Assert.Contains("and then?", prompt);
    }

    [Fact]
    public async Task TextAndFileTogether_AndAnOverlongId_Are400()
    {
        var engine = Replies("unused");
        using var factory = Server(engine, new Voices());
        using var client = factory.CreateClient();
        var both = Ask("hi", null);
        ((MultipartFormDataContent)both.Content!).Add(new ByteArrayContent([1]), "file", "a.wav");
        foreach (var request in new[] { both, Ask("hi", new string('x', VoiceConversations.MaxIdLength + 1)) })
        {
            using var response = await client.SendAsync(request);
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        }
        Assert.Empty(engine.Prompts);
    }

    private sealed class Clock : TimeProvider
    {
        public DateTimeOffset Now = new(2026, 12, 22, 12, 0, 0, TimeSpan.Zero);
        public override DateTimeOffset GetUtcNow() => Now;
    }

    [Fact]
    public async Task OldConversationsAreForgotten_AndLongOnesLoseTheirOldestHalf()
    {
        var ct = TestContext.Current.CancellationToken;
        var clock = new Clock();
        var all = new VoiceConversations(clock);
        async Task<int> Count(string id) { using var t = await all.BeginAsync(null, id, ct); return t.Before.Count; }

        using (var t = await all.BeginAsync(null, "a", ct)) { t.Remember("q", "an answer"); t.Remember("never answered", " "); }
        clock.Now += VoiceConversations.KeepFor;
        Assert.Equal(1, await Count("a")); // which also counts as use
        clock.Now += VoiceConversations.KeepFor + TimeSpan.FromSeconds(1);
        Assert.Equal(0, await Count("a"));

        using (var t = await all.BeginAsync(null, "long", ct))
        {
            string text = new('x', VoiceConversations.MaxCharacters / 8);
            for (int i = 0; i < 9; i++) t.Remember(i.ToString(), text);
            Assert.InRange(t.Before.Count, 3, 4);
            Assert.Equal("8", t.Before[^1].Question);
        }

        for (int i = 0; i < VoiceConversations.MaxConversations; i++)
        {
            clock.Now += TimeSpan.FromSeconds(1);
            using var t = await all.BeginAsync(null, "n" + i, ct);
            t.Remember("q", "a");
        }
        Assert.Equal(1, await Count("n1"));
        Assert.Equal(0, await Count("long")); // the oldest made room
    }
}
