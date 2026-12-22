using System.Net.Http.Headers;
using System.Text;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Plan 3.3: the streamed voice turn. The reply is spoken one sentence at a time, and each sentence is an event before the next one is
/// written. The scripted chat splits its text across chunks, so the sentence splitter is tested across chunk boundaries too.
/// </summary>
public sealed class AudioChatStreamingTests : IDisposable
{
    private static readonly byte[] FakeWav = Encoding.ASCII.GetBytes("RIFF-fake-sentence");

    private readonly List<WebApplicationFactory<Program>> _factories = [];

    public void Dispose()
    {
        foreach (var factory in _factories) factory.Dispose();
    }

    private sealed class FakeVoices : IVoiceEngines
    {
        public List<(string Text, string Voice)> Spoken { get; } = [];

        public string Transcribe(float[] samples, int sampleRate) => "tell me a short story";

        public IReadOnlyList<string> InstalledVoices { get; init; } = ["af_heart"];
        public VoiceClip Speak(string text, string voice)
        {
            Spoken.Add((text, voice));
            return new VoiceClip(FakeWav, 0.5);
        }
    }

    private (HttpClient Client, FakeVoices Voices) CreateClient(FakeInferenceEngine engine)
    {
        var voices = new FakeVoices();
        var factory = new WebApplicationFactory<Program>()
            .WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.AddSingleton<IInferenceEngine>(engine);
                s.AddSingleton<IVoiceEngines>(voices);
            }));
        _factories.Add(factory);
        return (factory.CreateClient(), voices);
    }

    private static MultipartFormDataContent StreamingUpload()
    {
        var form = new MultipartFormDataContent { { new StringContent("true"), "stream" } };
        var content = new ByteArrayContent(ToneWav(seconds: 1, sampleRate: 16000));
        content.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        form.Add(content, "file", "question.wav");
        return form;
    }

    [Theory]
    // The first piece may end at a pause once it has five words; later sentences stay whole.
    [InlineData("Once upon a time, a fox, thin and hungry, saw a crow. She, of course, sang.", "Once upon a time, a fox,|thin and hungry, saw a crow.|She, of course, sang.")]
    [InlineData("There are three good reasons: price, speed and size.", "There are three good reasons:|price, speed and size.")]
    [InlineData("Yes, of course. It is, as far as I know, Paris.", "Yes, of course.|It is, as far as I know, Paris.")]
    [InlineData("It has about 2,100,000 people in it.", "It has about 2,100,000 people in it.")]
    public void FirstPiece_MayEndAtAPause(string reply, string pieces)
    {
        var channel = System.Threading.Channels.Channel.CreateUnbounded<string>();
        using var tap = new OpenTail.Stingray.Server.Endpoints.SentenceTap(channel.Writer);
        foreach (char c in reply)
            tap.Write(Encoding.UTF8.GetBytes($$$"""data: {"choices":[{"delta":{"content":"{{{c}}}"}}]}""" + "\n\n"));
        tap.Complete();
        var spoken = new List<string>();
        while (channel.Reader.TryRead(out string? piece)) spoken.Add(piece);
        Assert.Equal(pieces.Split('|'), spoken);
        Assert.Equal(reply, tap.Reply);
    }

    /// <summary>The events of an SSE body, in order: (name, JSON data).</summary>
    private static List<(string Name, JsonElement Data)> Events(string body)
    {
        var events = new List<(string, JsonElement)>();
        foreach (string frame in body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
        {
            string name = "";
            string data = "";
            foreach (string line in frame.Split('\n'))
            {
                if (line.StartsWith("event: ", StringComparison.Ordinal)) name = line[7..];
                else if (line.StartsWith("data: ", StringComparison.Ordinal)) data = line[6..];
            }
            events.Add((name, JsonDocument.Parse(data).RootElement.Clone()));
        }
        return events;
    }

    [Fact]
    public async Task Each_sentence_is_spoken_and_sent_as_its_own_event_in_order_across_chunk_boundaries()
    {
        // The model's words arrive in pieces that cut through a sentence: "Hel" + "lo there. How are" + " you? Fine."
        var engine = new FakeInferenceEngine("test-model")
        {
            Steps = [[(GenerateChunkKind.Text, "Hel"), (GenerateChunkKind.Text, "lo there. How are"), (GenerateChunkKind.Text, " you? Fine.")]],
        };
        var (client, voices) = CreateClient(engine);

        using var form = StreamingUpload();
        var response = await client.PostAsync("/v1/audio/chat", form);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.StartsWith("text/event-stream", response.Content.Headers.ContentType!.ToString(), StringComparison.Ordinal);
        var events = Events(await response.Content.ReadAsStringAsync());

        Assert.Equal(["transcript", "sentence", "sentence", "sentence", "done"], events.Select(e => e.Name).ToArray());
        Assert.Equal("tell me a short story", events[0].Data.GetProperty("transcript").GetString());
        Assert.Equal(["Hello there.", "How are you?", "Fine."],
            events.Where(e => e.Name == "sentence").Select(e => e.Data.GetProperty("text").GetString()).ToArray());
        Assert.Equal([0, 1, 2], events.Where(e => e.Name == "sentence").Select(e => e.Data.GetProperty("index").GetInt32()).ToArray());
        Assert.Equal(FakeWav, Convert.FromBase64String(events[1].Data.GetProperty("audio_base64").GetString()!));

        var done = events[^1].Data;
        Assert.Equal("Hello there. How are you? Fine.", done.GetProperty("reply").GetString());
        Assert.Equal(3, done.GetProperty("sentences").GetInt32());

        // Speech ran once per sentence, with the chat's voice.
        Assert.Equal([("Hello there.", "af_heart"), ("How are you?", "af_heart"), ("Fine.", "af_heart")], voices.Spoken);
    }

    [Fact]
    public async Task A_numbers_and_abbreviations_inside_a_sentence_do_not_split_it()
    {
        var engine = new FakeInferenceEngine("test-model")
        {
            Steps = [[(GenerateChunkKind.Text, "It costs 3.5 dollars. Done.")]],
        };
        var (client, voices) = CreateClient(engine);

        using var form = StreamingUpload();
        var events = Events(await (await client.PostAsync("/v1/audio/chat", form)).Content.ReadAsStringAsync());

        Assert.Equal(["It costs 3.5 dollars.", "Done."],
            events.Where(e => e.Name == "sentence").Select(e => e.Data.GetProperty("text").GetString()).ToArray());
        Assert.Equal(2, voices.Spoken.Count);
    }

    [Fact]
    public async Task A_closing_quote_after_the_mark_and_a_line_break_each_end_a_sentence()
    {
        // A live reply had 'country."' and a blank line before the next paragraph; the sentences were not split there until the end.
        var engine = new FakeInferenceEngine("test-model")
        {
            Steps = [[(GenerateChunkKind.Text, "He said \"stop.\" Then he left.\nThe end.\n\nNext paragraph.")]],
        };
        var (client, voices) = CreateClient(engine);

        using var form = StreamingUpload();
        var events = Events(await (await client.PostAsync("/v1/audio/chat", form)).Content.ReadAsStringAsync());

        Assert.Equal(["He said \"stop.\"", "Then he left.", "The end.", "Next paragraph."],
            events.Where(e => e.Name == "sentence").Select(e => e.Data.GetProperty("text").GetString()).ToArray());
        Assert.Equal(4, voices.Spoken.Count);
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
