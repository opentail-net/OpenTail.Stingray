using System.Net.Http.Headers;
using System.Text;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Plan 3.4: <c>POST /v1/audio/chat</c> with fake speech engines and a scripted chat model. The transcript must reach the chat, the
/// reply must reach the speech, and the answer must carry both texts and the spoken WAV.
/// </summary>
public sealed class AudioChatServiceTests : IDisposable
{
    private static readonly byte[] FakeWav = Encoding.ASCII.GetBytes("RIFF-fake-spoken-reply");

    private readonly List<WebApplicationFactory<Program>> _factories = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
    }

    /// <summary>A transcription engine that returns a set text (or throws), and a speech engine that records what it was asked to say.</summary>
    private sealed class FakeVoices(string transcript, Exception? unavailable = null) : IVoiceEngines
    {
        public List<int> HeardSampleCounts { get; } = [];
        public List<(string Text, string Voice)> Spoken { get; } = [];

        public string Transcribe(float[] samples, int sampleRate)
        {
            if (unavailable is not null) throw unavailable;
            HeardSampleCounts.Add(samples.Length);
            return transcript;
        }

        public IReadOnlyList<string> InstalledVoices { get; init; } = ["af_heart"];
        public VoiceClip Speak(string text, string voice)
        {
            Spoken.Add((text, voice));
            return new VoiceClip(FakeWav, 1.5);
        }
    }

    private (HttpClient Client, FakeInferenceEngine Engine, FakeVoices Voices) CreateClient(
        FakeVoices voices, string reply)
    {
        var engine = new FakeInferenceEngine("test-model", [(GenerateChunkKind.Text, reply)]);
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.AddSingleton<IInferenceEngine>(engine);
                s.AddSingleton<IVoiceEngines>(voices);
            }));
        _factories.Add(factory);
        return (factory.CreateClient(), engine, voices);
    }

    private static MultipartFormDataContent Upload(string? conversationId = null)
    {
        var form = new MultipartFormDataContent();
        if (conversationId is not null) form.Add(new StringContent(conversationId), "conversation_id");
        var content = new ByteArrayContent(ToneWav(seconds: 1, sampleRate: 16000));
        content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        form.Add(content, "file", "question.wav");
        return form;
    }

    [Fact]
    public async Task The_transcript_reaches_the_chat_and_the_reply_reaches_the_speech_and_the_answer_carries_both()
    {
        var (client, engine, voices) = CreateClient(new FakeVoices("hello there"), "Hi there, how can I help?");

        using var form = Upload(conversationId: "c-7");
        var resp = await client.PostAsync("/v1/audio/chat", form);

        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        var root = JsonDocument.Parse(await resp.Content.ReadAsStringAsync()).RootElement;
        Assert.Equal("hello there", root.GetProperty("transcript").GetString());
        Assert.Equal("Hi there, how can I help?", root.GetProperty("reply").GetString());
        Assert.Equal("c-7", root.GetProperty("conversation_id").GetString());
        Assert.Equal("wav", root.GetProperty("audio_format").GetString());
        Assert.Equal(FakeWav, Convert.FromBase64String(root.GetProperty("audio_base64").GetString()!));
        var timings = root.GetProperty("timings_seconds");
        foreach (string stage in new[] { "transcribe", "reply", "speak" })
            Assert.True(timings.GetProperty(stage).GetDouble() >= 0, $"no timing for {stage}");

        Assert.Equal([16000], voices.HeardSampleCounts);
        Assert.Equal([("Hi there, how can I help?", "af_heart")], voices.Spoken);
        var prompt = Assert.Single(engine.Prompts);
        Assert.Contains("hello there", prompt, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(null, "false", true, false)]
    [InlineData(null, "true", true, false)]
    [InlineData("Talk like a pirate.", "false", false, true)]
    [InlineData("Talk like a pirate.", "true", false, true)]
    [InlineData("", "false", false, false)]
    public async Task The_model_is_told_that_it_is_heard_unless_the_client_sends_its_own_instructions(string? instructions, string stream, bool usual, bool own)
    {
        var (client, engine, _) = CreateClient(new FakeVoices("hello there"), "Hi there.");
        using var form = Upload();
        form.Add(new StringContent(stream), "stream");
        if (instructions is not null) form.Add(new StringContent(instructions), "instructions");

        var resp = await client.PostAsync("/v1/audio/chat", form);
        await resp.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        string prompt = Assert.Single(engine.Prompts);
        Assert.Equal((usual, own), (prompt.Contains("spoken aloud", StringComparison.Ordinal), prompt.Contains("pirate", StringComparison.Ordinal)));
    }

    [Fact]
    public async Task A_transcript_of_only_non_speech_is_422_and_no_chat_turn_or_speech_runs()
    {
        var (client, engine, voices) = CreateClient(new FakeVoices("[BLANK_AUDIO]"), "unused");

        using var form = Upload();
        var resp = await client.PostAsync("/v1/audio/chat", form);

        Assert.Equal(HttpStatusCode.UnprocessableEntity, resp.StatusCode);
        Assert.Contains("no_speech", await resp.Content.ReadAsStringAsync());
        Assert.Empty(engine.Prompts);
        Assert.Empty(voices.Spoken);
    }

    [Fact]
    public async Task A_transcription_model_that_is_not_installed_is_503_and_nothing_else_runs()
    {
        var unavailable = new TranscriptionModelUnavailableException("whisper-base", "The transcription model is not installed.");
        var (client, engine, voices) = CreateClient(new FakeVoices("unused", unavailable), "unused");

        using var form = Upload();
        var resp = await client.PostAsync("/v1/audio/chat", form);

        Assert.Equal(HttpStatusCode.ServiceUnavailable, resp.StatusCode);
        Assert.Contains("model_not_installed", await resp.Content.ReadAsStringAsync());
        Assert.Empty(engine.Prompts);
        Assert.Empty(voices.Spoken);
    }

    /// <summary>A 16-bit mono PCM WAV of a quiet tone, loud enough to pass the silence gate.</summary>
    private static byte[] ToneWav(int seconds, int sampleRate)
    {
        int frames = seconds * sampleRate;
        int dataBytes = frames * 2;
        var bytes = new byte[44 + dataBytes];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(bytes, 0);
        BitConverter.GetBytes(36 + dataBytes).CopyTo(bytes, 4);
        Encoding.ASCII.GetBytes("WAVEfmt ").CopyTo(bytes, 8);
        BitConverter.GetBytes(16).CopyTo(bytes, 16);
        BitConverter.GetBytes((short)1).CopyTo(bytes, 20);
        BitConverter.GetBytes((short)1).CopyTo(bytes, 22);
        BitConverter.GetBytes(sampleRate).CopyTo(bytes, 24);
        BitConverter.GetBytes(sampleRate * 2).CopyTo(bytes, 28);
        BitConverter.GetBytes((short)2).CopyTo(bytes, 32);
        BitConverter.GetBytes((short)16).CopyTo(bytes, 34);
        Encoding.ASCII.GetBytes("data").CopyTo(bytes, 36);
        BitConverter.GetBytes(dataBytes).CopyTo(bytes, 40);
        for (int i = 0; i < frames; i++)
            BitConverter.GetBytes((short)(Math.Sin(2 * Math.PI * 440 * i / sampleRate) * 6000)).CopyTo(bytes, 44 + 2 * i);
        return bytes;
    }
}
