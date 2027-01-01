using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Voice;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>The live voice connection with stand-ins for the models: sound is speech when it is loud, and the transcript names its length.</summary>
public sealed class RealtimeVoiceTests
{
    private const int Rate = SpeechTurnDetector.Rate;

    private static float[] Tone(int ms) => [.. Enumerable.Range(0, Rate * ms / 1000).Select(i => 0.3f * MathF.Sin(i * 0.05f))];
    private static float[] Quiet(int ms) => new float[Rate * ms / 1000];
    private static float Loudness(float[] frame) => frame.Any(x => MathF.Abs(x) > 0.05f) ? 0.9f : 0.05f;

    // ---- the detector ----

    [Fact]
    public void ATurn_StartsWithItsLeadIn_AndEndsAfterTheSilence_HoweverTheSoundIsCutUp()
    {
        foreach (int piece in new[] { 100, 768, 5000 })
        {
            var detector = new SpeechTurnDetector(Loudness);
            var events = new List<TurnEvent>();
            foreach (var part in Quiet(1000).Concat(Tone(600)).Concat(Quiet(1000)).Chunk(piece)) events.AddRange(detector.Push(part));

            Assert.Equal(2, events.Count);
            Assert.Null(events[0].Audio);
            Assert.InRange(events[0].AtMs, 640, 760);    // the 300 ms before the tone at 1000 ms
            Assert.InRange(events[1].AtMs, 2070, 2200);  // 500 ms after its end at 1600 ms
            Assert.InRange(events[1].Audio!.Length / (Rate / 1000), 1350, 1520);
            Assert.False(detector.Speaking);
        }
    }

    [Fact]
    public void AClick_IsNoTurn_AndAShortPause_DoesNotEndOne()
    {
        var detector = new SpeechTurnDetector(Loudness);
        Assert.Empty(detector.Push([.. Quiet(300), .. Tone(30), .. Quiet(1000)]));
        var events = detector.Push([.. Tone(400), .. Quiet(300), .. Tone(400), .. Quiet(800)]);
        Assert.Equal(2, events.Count);
        Assert.True(events[1].Audio!.Length > Rate * 1.5);
    }

    [Fact]
    public void WithSmartTurn_AFinishedSentence_EndsAtOnce_AndAnUnfinishedOne_IsWaitedFor()
    {
        var asked = new List<int>();
        bool done = false;
        var detector = new SpeechTurnDetector(Loudness, said => { asked.Add(said.Length); return done ? 0.9f : 0.1f; }) { Settings = TurnSettings.Default with { SilenceMs = 4000, AskAfterMs = 200 } };
        Assert.Single(detector.Push([.. Quiet(1000), .. Tone(600), .. Quiet(1500)])); // not finished: no end after 1.5 s
        Assert.InRange(Assert.Single(asked), 16000 * 1.05, 16000 * 1.25);              // asked once, with the turn so far at 16 kHz: lead-in, tone, 0.2 s
        done = true;
        var ended = Assert.Single(detector.Push([.. Tone(600), .. Quiet(600)]));
        Assert.InRange(ended.AtMs, 3900, 3980); // 0.2 s after the second tone, which ends at 3700 ms
        Assert.Equal(2, asked.Count);

        done = false;
        asked.Clear();
        Assert.Equal(2, detector.Push([.. Tone(9000), .. Quiet(4200)]).Count); // never finished: the longest wait ends it
        Assert.Equal(8 * 16000, Assert.Single(asked));                          // it listens to the last 8 seconds
    }

    /// <summary>The real models on a tracked clip: the whole sentence ends the turn soon after it, the first two seconds of it do not.</summary>
    [Fact]
    public void RealSmartTurn_EndsAFinishedSentenceSoon_AndWaitsForAnUnfinishedOne()
    {
        var models = new VoiceDetectors();
        var (voice, turnEnd) = (models.Open(), models.OpenTurnEnd());
        Assert.SkipWhen(voice is null || turnEnd is null, "silero_vad.onnx or smart-turn-v3.2-f32.gguf is not on this computer.");
        string root = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(root, "OpenTail.Stingray.slnx"))) root = Path.GetDirectoryName(root)!;
        var (samples, rate, _) = WavReader.ReadWav(Path.Combine(root, "docs", "audio-samples", "tts-mms.wav"));
        float[] sentence = AudioResampler.Resample(samples, rate, Rate);
        int? EndOf(float[] said)
        {
            var detector = new SpeechTurnDetector(models.Open()!, turnEnd) { Settings = TurnSettings.Default with { SilenceMs = 4000, AskAfterMs = 200 } };
            return detector.Push([.. said, .. Quiet(1500)]).Where(e => e.Audio is not null).Select(e => (int?)(e.AtMs - said.Length * 1000 / Rate)).SingleOrDefault();
        }
        Assert.InRange(EndOf(sentence) ?? 9999, -300, 400); // the clip ends with a little silence of its own
        Assert.Null(EndOf(sentence[..(2 * Rate)]));
    }

    [Fact]
    public void SomeoneWhoNeverPauses_IsCutAtTheLimit()
    {
        var detector = new SpeechTurnDetector(_ => 0.9f);
        var ends = detector.Push(new float[Rate / 1000 * (SpeechTurnDetector.LongestTurnMs + 1000)]).Where(e => e.Audio is not null).ToList();
        Assert.Single(ends);
    }

    // ---- the connection ----

    private sealed class Detectors(bool installed, bool smartTurn) : VoiceDetectors
    {
        public override Func<float[], float>? Open() => installed ? Loudness : null;
        public override Func<float[], float>? OpenTurnEnd() => smartTurn ? _ => 0.9f : null;
    }

    [Theory]
    [InlineData(false, false, 24000)]
    [InlineData(true, false, 24000 - 7200 + 1200)]
    [InlineData(true, true, 7200 + 2 * 1200)]
    public void QuietEnds_AreCutOnlyWhereAsked(bool start, bool end, int length)
    {
        float[] clip = [.. new float[7200], .. Enumerable.Repeat(0.5f, 7200), .. new float[9600]];
        float[] cut = RealtimeVoiceSession.WithoutPauses(clip, start, end);
        Assert.Equal(length, cut.Length);
        Assert.Equal(7200, cut.Count(x => x != 0));
        Assert.Equal(300, RealtimeVoiceSession.WithoutPauses(new float[300], true, true).Length); // silence stays as it is
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void StreamingQuietEnds_PreserveMiddlePauses_RegardlessOfChunkSize(bool start, bool end)
    {
        float[] audio = [.. Quiet(300), .. Enumerable.Repeat(0.5f, 2400), .. Quiet(200), .. Enumerable.Repeat(0.3f, 2400), .. Quiet(300)];
        float[] Run(int size)
        {
            var trim = new QuietEnds(start, end);
            var result = new List<float>();
            foreach (var part in audio.Chunk(size)) result.AddRange(trim.Push(part));
            result.AddRange(trim.Finish());
            return result.ToArray();
        }
        Assert.Equal(Run(audio.Length), Run(137));
        Assert.Equal(4800, Run(137).Count(x => x != 0));
    }

    private sealed class Voices : IVoiceEngines
    {
        public string? HoldAt { get; init; }
        public ManualResetEventSlim Holding { get; } = new();
        public ManualResetEventSlim Release { get; } = new();
        public Queue<string> Hears { get; init; } = new();
        public string? LastVoice;
        public List<string> Spoken { get; } = [];
        public IReadOnlyList<string> InstalledVoices { get; init; } = ["af_heart", "bf_emma", "piper-lessac"];

        public string Transcribe(float[] samples, int sampleRate)
        {
            Assert.Equal(Rate, sampleRate);
            return Hears.Dequeue();
        }

        public VoiceClip Speak(string text, string voice)
        {
            LastVoice = voice;
            Spoken.Add(voice);
            if (text == HoldAt)
            {
                Holding.Set();
                Release.Wait(TimeSpan.FromSeconds(20));
            }
            return new VoiceClip(WavWriter.ToWavBytes(new float[Rate], Rate), 1.0); // one second a sentence
        }
    }

    private sealed class StreamingVoices : IVoiceEngines
    {
        public ManualResetEventSlim Stopped { get; } = new();
        public IReadOnlyList<string> InstalledVoices => ["af_heart"];
        public string Transcribe(float[] samples, int sampleRate) => "hello";
        public VoiceClip Speak(string text, string voice) => throw new InvalidOperationException("Expected streaming.");
        public bool Streams(string voice) => true;
        public void Speak(string text, string voice, Func<float[], bool> piece)
        {
            try { while (piece(Enumerable.Repeat(0.2f, 1920).ToArray())) Thread.Sleep(10); }
            finally { Stopped.Set(); }
        }
    }

    private sealed class Talk(WebApplicationFactory<Program> factory, WebSocket socket) : IDisposable
    {
        public List<JsonNode> Seen { get; } = [];

        public static async Task<Talk> OpenAsync(FakeInferenceEngine engine, IVoiceEngines voices, bool detector = true, bool smartTurn = false)
        {
            var factory = Server(engine, voices, detector, smartTurn);
            var talk = new Talk(factory, await factory.Server.CreateWebSocketClient().ConnectAsync(new Uri("ws://localhost/v1/realtime"), default));
            await talk.UntilAsync("session.created");
            return talk;
        }

        public static WebApplicationFactory<Program> Server(FakeInferenceEngine engine, IVoiceEngines voices, bool detector = true, bool smartTurn = false) =>
            new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
            {
                s.AddSingleton<IInferenceEngine>(engine);
                s.AddSingleton(voices);
                s.AddSingleton<VoiceDetectors>(new Detectors(detector, smartTurn));
            }));

        public Task SendAsync(string json) => socket.SendAsync(Encoding.UTF8.GetBytes(json), WebSocketMessageType.Text, true, default);

        public Task HearAsync(params float[][] sound)
        {
            short[] pcm = [.. sound.SelectMany(x => x).Select(x => (short)(x * 32767))];
            return SendAsync($$"""{"type":"input_audio_buffer.append","audio":"{{Convert.ToBase64String(MemoryMarshal.AsBytes(pcm.AsSpan()))}}"}""");
        }

        /// <summary>Reads events up to the first of this type.</summary>
        public async Task<JsonNode> UntilAsync(string type)
        {
            using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(20));
            var buffer = new byte[1 << 20];
            while (true)
            {
                int n = 0;
                WebSocketReceiveResult part;
                do
                {
                    part = await socket.ReceiveAsync(new ArraySegment<byte>(buffer, n, buffer.Length - n), limit.Token);
                    n += part.Count;
                } while (!part.EndOfMessage);
                var e = JsonNode.Parse(buffer.AsSpan(0, n))!;
                Seen.Add(e);
                if ((string?)e["type"] == type) return e;
                Assert.True((string?)e["type"] != "error" || type == "error", e.ToJsonString());
            }
        }

        public Task CloseAsync() => socket.CloseAsync(WebSocketCloseStatus.NormalClosure, null, default);

        public IEnumerable<string> Types => Seen.Select(e => (string)e["type"]!);

        public void Dispose()
        {
            socket.Dispose();
            factory.Dispose();
        }
    }

    private static FakeInferenceEngine Replies(params string[] replies) =>
        new("test-model") { Steps = [.. replies.Select(r => new[] { (GenerateChunkKind.Text, r) })] };

    private static string Word(JsonNode done) => (string)done["response"]!["output"]![0]!["content"]![0]!["transcript"]!;

    [Fact]
    public async Task StreamingVoice_SendsAudioBeforeCompletion_AndStopsOnCancel()
    {
        var voices = new StreamingVoices();
        using var talk = await Talk.OpenAsync( Replies("A long answer."), voices);
        await talk.HearAsync(Tone(600), Quiet(700));
        await talk.UntilAsync("response.output_audio.delta");
        Assert.False(voices.Stopped.IsSet);
        await talk.SendAsync("""{"type":"response.cancel"}""");
        var done = await talk.UntilAsync("response.done");
        Assert.Equal("cancelled", (string?)done["response"]!["status"]);
        Assert.True(voices.Stopped.Wait(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public async Task ASpokenTurn_IsHeardAnsweredAndSpoken_AndTheNextOneRemembersIt()
    {
        var engine = Replies("Paris. It is big.", "Two million.");
        var voices = new Voices { Hears = new(["capital of France?", "how many people?"]) };
        using var talk = await Talk.OpenAsync(engine, voices);

        await talk.HearAsync(Quiet(500), Tone(600), Quiet(700));
        var done = await talk.UntilAsync("response.done");
        Assert.Equal("completed", (string?)done["response"]!["status"]);
        Assert.Equal("Paris. It is big.", Word(done));
        Assert.Equal(
            ["session.created", "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed",
             "conversation.item.added", "conversation.item.done", "conversation.item.input_audio_transcription.completed", "response.created",
             "response.output_item.added", "response.content_part.added", "response.output_audio_transcript.delta", "response.output_audio.delta",
             "response.output_audio.done", "response.output_audio_transcript.done", "response.output_item.done", "response.done"],
            talk.Types.Distinct());
        int bytes = talk.Seen.Where(e => (string?)e["type"] == "response.output_audio.delta").Sum(e => Convert.FromBase64String((string)e["delta"]!).Length);
        Assert.Equal(2 * Rate * 2, bytes); // two sentences of a second, 16-bit

        await talk.HearAsync(Tone(600), Quiet(700));
        await talk.UntilAsync("response.done");
        Assert.Contains("spoken aloud", engine.Prompts[1]);
        Assert.Contains("capital of France?", engine.Prompts[1]);
        Assert.Contains("Paris. It is big.", engine.Prompts[1]);
    }

    [Fact]
    public async Task TalkingOverAnAnswer_StopsIt_AndOnlyWhatWasHeardIsRemembered()
    {
        var engine = Replies("One. Two. Three. Four.", "Fine.");
        var voices = new Voices { HoldAt = "Three.", Hears = new(["count", "stop"]) };
        using var talk = await Talk.OpenAsync(engine, voices);
        await talk.HearAsync(Tone(600), Quiet(700));
        var item = await talk.UntilAsync("response.output_item.added");
        voices.Holding.Wait(TimeSpan.FromSeconds(20));

        await talk.HearAsync(Tone(600));
        await talk.UntilAsync("input_audio_buffer.speech_started");
        // The page had played 0.4 s: "Two." starts at 1 s and was not heard.
        await talk.SendAsync($$"""{"type":"conversation.item.truncate","item_id":"{{item["item"]!["id"]}}","content_index":0,"audio_end_ms":400}""");
        await talk.SendAsync("""{"type":"session.update","session":{"type":"realtime"}}""");
        await talk.UntilAsync("session.updated"); // so the cut has been read
        voices.Release.Set();
        var done = await talk.UntilAsync("response.done");
        Assert.Equal("cancelled", (string?)done["response"]!["status"]);
        Assert.Equal("One.", Word(done));

        await talk.HearAsync(Quiet(700));
        await talk.UntilAsync("response.done");
        Assert.Contains("One.", engine.Prompts[1]);
        Assert.DoesNotContain("Two.", engine.Prompts[1]);
    }

    [Fact]
    public async Task GoingOnTalkingBeforeTheAnswerStarts_AddsToTheQuestion()
    {
        var engine = Replies("Unused.", "Sunny.");
        var voices = new Voices { HoldAt = "Unused.", Hears = new(["what is the weather", "in Paris?"]) };
        using var talk = await Talk.OpenAsync(engine, voices);
        await talk.HearAsync(Tone(600), Quiet(700));
        await talk.UntilAsync("response.created");
        voices.Holding.Wait(TimeSpan.FromSeconds(20));
        await talk.HearAsync(Tone(600));
        await talk.UntilAsync("input_audio_buffer.speech_started");
        voices.Release.Set();
        await talk.UntilAsync("response.done");
        await talk.HearAsync(Quiet(700));
        Assert.Equal("Sunny.", Word(await talk.UntilAsync("response.done")));
        Assert.Contains("what is the weather in Paris?", engine.Prompts[1]);
    }

    [Fact]
    public async Task ACoughWhileTheModelThinks_DoesNotLoseTheQuestion()
    {
        var engine = Replies("Unused.", "Sunny.");
        var voices = new Voices { HoldAt = "Unused.", Hears = new(["what is the weather?", ""]) };
        using var talk = await Talk.OpenAsync(engine, voices);
        await talk.HearAsync(Tone(600), Quiet(700));
        await talk.UntilAsync("response.created");
        voices.Holding.Wait(TimeSpan.FromSeconds(20));
        await talk.HearAsync(Tone(200), Quiet(700));
        await talk.UntilAsync("input_audio_buffer.committed");
        voices.Release.Set();
        Assert.Equal("cancelled", (string?)(await talk.UntilAsync("response.done"))["response"]!["status"]);
        Assert.Equal("Sunny.", Word(await talk.UntilAsync("response.done")));
        Assert.Contains("what is the weather?", engine.Prompts[1]);
    }

    private static string Typed(string text) =>
        $$$"""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"{{{text}}}"}]}}""";

    [Fact]
    public async Task AQuestionTypedDuringAnAnswer_IsTheNextQuestion()
    {
        var engine = Replies("First answer.", "Second answer.");
        var voices = new Voices { HoldAt = "First answer." };
        using var talk = await Talk.OpenAsync(engine, voices, detector: false);
        await talk.SendAsync(Typed("question one"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.created");
        voices.Holding.Wait(TimeSpan.FromSeconds(20));
        await talk.SendAsync(Typed("question two"));
        await talk.SendAsync("""{"type":"response.create"}""");
        voices.Release.Set();
        await talk.UntilAsync("response.done");
        Assert.Equal("Second answer.", Word(await talk.UntilAsync("response.done")));
        Assert.Contains("First answer.", engine.Prompts[1]);
        Assert.Contains("question two", engine.Prompts[1]);
    }

    [Fact]
    public async Task AnAnswerCancelledBeforeItBegan_LeavesTheOneBeforeItAlone()
    {
        var engine = Replies("First answer.", "Never said.", "Third answer.");
        using var talk = await Talk.OpenAsync(engine, new Voices(), detector: false);
        await talk.SendAsync(Typed("question one"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.done");

        await talk.SendAsync(Typed("question two"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.SendAsync("""{"type":"response.cancel"}""");
        var item = await talk.UntilAsync("response.output_item.added");
        Assert.Equal("cancelled", (string?)(await talk.UntilAsync("response.done"))["response"]!["status"]);
        await talk.SendAsync($$"""{"type":"conversation.item.truncate","item_id":"{{item["item"]!["id"]}}","content_index":0,"audio_end_ms":0}""");
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.done");
        Assert.Contains("First answer.", engine.Prompts[^1]);
        Assert.Contains("question two", engine.Prompts[^1]);
    }

    [Fact]
    public async Task TurnsWithoutEnd_AreRefused_AndLeavingDropsTheOnesThatWait()
    {
        var engine = Replies("Held.");
        var voices = new Voices { HoldAt = "Held.", Hears = new(Enumerable.Repeat("more", 20)) };
        using var talk = await Talk.OpenAsync(engine, voices, detector: false);
        await talk.SendAsync(Typed("question"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.created");
        voices.Holding.Wait(TimeSpan.FromSeconds(20));
        for (int i = 0; i < 9; i++)
        {
            await talk.HearAsync(Tone(100));
            await talk.SendAsync("""{"type":"input_audio_buffer.commit"}""");
        }
        Assert.Contains("Too many turns", (string)(await talk.UntilAsync("error"))["error"]!["message"]!);

        var closing = talk.CloseAsync();
        await Task.Delay(200); // the close arrives while the voice is still at work
        voices.Release.Set();
        await closing.WaitAsync(TimeSpan.FromSeconds(20));
        Assert.Equal(20, voices.Hears.Count);
    }

    [Fact]
    public async Task WithoutDetection_TheClientCommits_AndTypedTextIsAnsweredWithItsVoiceAndInstructions()
    {
        var engine = Replies("Hello.", "Yes.");
        var voices = new Voices { Hears = new(["spoken question"]) };
        using var talk = await Talk.OpenAsync(engine, voices, detector: false);
        await talk.SendAsync("""{"type":"session.update","session":{"type":"realtime","instructions":"Talk like a pirate.","audio":{"output":{"voice":"bf_emma"}}}}""");
        await talk.UntilAsync("session.updated");
        await talk.SendAsync("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"typed question"}]}}""");
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.done");
        Assert.Contains("Talk like a pirate.", engine.Prompts[0]);
        Assert.Contains("typed question", engine.Prompts[0]);
        Assert.Equal("bf_emma", voices.LastVoice);

        await talk.HearAsync(Tone(600));
        await talk.SendAsync("""{"type":"input_audio_buffer.commit"}""");
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.done");
        Assert.Contains("spoken question", engine.Prompts[1]);
    }

    [Theory]
    [InlineData("""{"type":"no.such.event","event_id":"e1"}""", "not supported")]
    [InlineData("""{"type":"response.create","event_id":"e1"}""", "nothing to answer")]
    [InlineData("""{"type":"session.update","event_id":"e1","session":{"audio":{"output":{"voice":"../../secret"}}}}""", "Installed voices: af_heart, bf_emma, piper-lessac.")]
    [InlineData("""{"type":"session.update","event_id":"e1","session":{"audio":{"output":{"voice":"af_nobody"}}}}""", "'af_nobody' is not installed")]
    [InlineData("""{"type":"session.update","event_id":"e1","session":{"audio":{"output":{"voice":{"id":"bf_emma"}}}}}""", "not installed")]
    [InlineData("""{"type":"session.update","event_id":"e1","session":{"audio":{"input":{"format":{"type":"audio/pcmu"}}}}}""", "24000")]
    [InlineData("""{"type":"session.update","event_id":"e1","session":{"audio":{"input":{"turn_detection":{"type":"server_vad"}}}}}""", "Silero")]
    [InlineData("""{"type":"input_audio_buffer.append","event_id":"e1","audio":"!!"}""", "")]
    [InlineData("not json", "")]
    [InlineData("""{"type":"session.update","event_id":"e1"}""", "required field")]
    [InlineData("""{"type":"conversation.item.truncate","event_id":"e1"}""", "required field")]
    public async Task AMistake_IsAnsweredWithAnError_AndTheConversationGoesOn(string message, string says)
    {
        using var talk = await Talk.OpenAsync(Replies("Hi."), new Voices(), detector: false);
        await talk.SendAsync(message);
        Assert.Contains(says, (string)(await talk.UntilAsync("error"))["error"]!["message"]!);
        await talk.SendAsync("""{"type":"input_audio_buffer.clear"}""");
        await talk.UntilAsync("input_audio_buffer.cleared");
    }

    [Fact]
    public async Task SemanticTurns_NeedSmartTurn_AndAreDescribedAsTheyWereAskedFor()
    {
        const string ask = """{"type":"session.update","session":{"type":"realtime","audio":{"input":{"turn_detection":{"type":"semantic_vad","eagerness":"high"}}}}}""";
        using (var without = await Talk.OpenAsync(Replies("Hi."), new Voices()))
        {
            await without.SendAsync(ask);
            Assert.Contains("smart-turn", (string)(await without.UntilAsync("error"))["error"]!["message"]!);
        }
        using var talk = await Talk.OpenAsync(Replies("Hi."), new Voices(), smartTurn: true);
        await talk.SendAsync(ask);
        var detection = (await talk.UntilAsync("session.updated"))["session"]!["audio"]!["input"]!["turn_detection"]!;
        Assert.Equal(("semantic_vad", "high"), ((string)detection["type"]!, (string)detection["eagerness"]!));
        await talk.SendAsync("""{"type":"session.update","session":{"type":"realtime","audio":{"input":{"turn_detection":{"type":"server_vad"}}}}}""");
        detection = (await talk.UntilAsync("session.updated"))["session"]!["audio"]!["input"]!["turn_detection"]!;
        Assert.Equal(("server_vad", 500), ((string)detection["type"]!, (int)detection["silence_duration_ms"]!));
    }

    private static string Choose(string voice) =>
        $$$$$"""{"type":"session.update","session":{"type":"realtime","instructions":"Talk as {{{{{voice}}}}}.","audio":{"output":{"voice":"{{{{{voice}}}}}"}}}}""";

    private static string VoiceOf(JsonNode session) => (string)session["session"]!["audio"]!["output"]!["voice"]!;

    [Fact]
    public async Task AVoiceThatIsNotInstalled_ChangesNothing_AndOneChosenDuringAnAnswer_StartsWithTheNext()
    {
        var engine = Replies("One. Two.", "Three.");
        var voices = new Voices { HoldAt = "One." };
        using var talk = await Talk.OpenAsync(engine, voices, detector: false);
        await talk.SendAsync(Choose("bf_emma"));
        Assert.Equal("bf_emma", VoiceOf(await talk.UntilAsync("session.updated")));
        await talk.SendAsync(Choose("af_nobody"));
        await talk.UntilAsync("error");

        await talk.SendAsync(Typed("question"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.created");
        voices.Holding.Wait(TimeSpan.FromSeconds(20));
        await talk.SendAsync(Choose("piper-lessac"));
        Assert.Equal("piper-lessac", VoiceOf(await talk.UntilAsync("session.updated")));
        voices.Release.Set();
        await talk.UntilAsync("response.done");
        Assert.Equal(["bf_emma", "bf_emma"], voices.Spoken);
        Assert.Contains("Talk as bf_emma.", engine.Prompts[0]); // the refused update did not change the instructions either

        await talk.SendAsync(Typed("again"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.done");
        Assert.Equal("piper-lessac", voices.LastVoice);
    }

    [Fact]
    public async Task WithoutKokoro_TheSessionStartsWithPiper()
    {
        var voices = new Voices { InstalledVoices = ["piper-lessac"] };
        using var talk = await Talk.OpenAsync(Replies("Hi."), voices, detector: false);
        Assert.Equal("piper-lessac", VoiceOf(talk.Seen[0]));
        await talk.SendAsync(Typed("question"));
        await talk.SendAsync("""{"type":"response.create"}""");
        await talk.UntilAsync("response.done");
        Assert.Equal("piper-lessac", voices.LastVoice);
    }

    [Fact]
    public async Task OnlyThisServersPages_MayConnect_AndThePageIsServed()
    {
        using var factory = Talk.Server(Replies("x"), new Voices());
        async Task<bool> Connects(string? origin)
        {
            var client = factory.Server.CreateWebSocketClient();
            if (origin is not null) client.ConfigureRequest = r => r.Headers.Origin = origin;
            try { using var s = await client.ConnectAsync(new Uri("ws://localhost/v1/realtime"), default); return true; }
            catch (InvalidOperationException) { return false; }
        }
        Assert.True(await Connects(null));
        Assert.True(await Connects("http://localhost"));
        Assert.False(await Connects("https://example.com"));
        Assert.False(await Connects("null"));

        using var http = factory.CreateClient();
        Assert.Contains("/v1/realtime", await http.GetStringAsync("/voice"));
        using var plain = await http.GetAsync("/v1/realtime");
        Assert.Equal(HttpStatusCode.UpgradeRequired, plain.StatusCode);
    }

    /// <summary>The real Silero, Parakeet v3 and Kokoro; only the chat model is a stand-in. A recorded sentence goes in at the speed of a microphone.</summary>
    [Fact]
    public async Task RealListeningAndSpeech_HoldATurn()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_HEAVY_TESTS") == "1", "real-weight test: set STINGRAY_RUN_HEAVY_TESTS=1");
        string? parakeet = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("parakeet-tdt-0.6b-v3-q4_k.gguf");
        string? clip = null;
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null && clip is null; dir = dir.Parent)
            clip = Path.Combine(dir.FullName, "docs", "audio-samples", "piper-lessac-sample.wav") is var path && File.Exists(path) ? path : null;
        Assert.SkipUnless(parakeet is not null && clip is not null && OpenTail.Stingray.Audio.Vad.SileroVad.TryLoadDefault() is not null
            && OpenTail.Stingray.Core.Catalog.ModelHome.TryResolveModelPath("kokoro-82m", out _), "Parakeet v3, Silero, Kokoro or the clip is missing");

        var voices = new CatalogVoiceEngines(new InstalledWhisperPipelineProvider(() => new OpenTail.Stingray.Core.Catalog.ModelHome(Path.GetDirectoryName(parakeet)!)));
        voices.Transcribe(new float[Rate], Rate); // load it, as after a first question
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(b => b.ConfigureServices(s =>
        {
            s.AddSingleton<IInferenceEngine>(Replies("Hello to you too. How can I help?"));
            s.AddSingleton<IVoiceEngines>(voices);
        }));
        using var talk = new Talk(factory, await factory.Server.CreateWebSocketClient().ConnectAsync(new Uri("ws://localhost/v1/realtime"), default));
        await talk.UntilAsync("session.created");

        var (samples, rate, _) = WavReader.ReadWav(clip!);
        float[] sound = [.. Quiet(500), .. AudioResampler.Resample(samples, rate, Rate), .. Quiet(1200)];
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var speaking = Task.Run(async () =>
        {
            int sent = 0;
            foreach (var part in sound.Chunk(Rate / 20))
            {
                await talk.HearAsync(part);
                sent += part.Length;
                await Task.Delay(Math.Max(0, sent * 1000 / Rate - (int)clock.ElapsedMilliseconds));
            }
        });
        int started = (int)(await talk.UntilAsync("input_audio_buffer.speech_started"))["audio_start_ms"]!;
        int stopped = (int)(await talk.UntilAsync("input_audio_buffer.speech_stopped"))["audio_end_ms"]!;
        long end = clock.ElapsedMilliseconds;
        string heard = (string)(await talk.UntilAsync("conversation.item.input_audio_transcription.completed"))["transcript"]!;
        long words = clock.ElapsedMilliseconds;
        await talk.UntilAsync("response.output_audio.delta");
        long first = clock.ElapsedMilliseconds;
        var done = await talk.UntilAsync("response.done");
        await speaking;
        Console.Error.WriteLine($"[Voice] turn {started}-{stopped} ms of {sound.Length * 1000L / Rate}; heard '{heard}' {words - end} ms after the turn ended, first sound after {first - end} ms");
        Assert.Contains("ello from", heard);
        Assert.Equal("completed", (string?)done["response"]!["status"]);
    }
}
