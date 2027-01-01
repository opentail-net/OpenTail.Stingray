using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Endpoints;

namespace OpenTail.Stingray.Server.Voice;

/// <summary>
/// One live voice conversation over a WebSocket, in the message format of the OpenAI Realtime API (the parts in docs/guides/voice-chat.md): microphone
/// sound comes in, the detector finds the turns, each turn is transcribed and answered by the chat model, and the answer goes out sentence by sentence.
/// Talking over an answer stops it. The conversation lives as long as the connection.
/// </summary>
internal sealed class RealtimeVoiceSession(WebSocket socket, IServiceProvider services, Func<float[], float>? detector, Func<float[], float>? turnEnd, CancellationToken aborted)
{
    private const int LongestMessage = 20 * 1024 * 1024;

    /// <summary>Turns heard but not answered yet, and the characters of a question. A client that sends more has lost the plot; it gets an error.</summary>
    private const int MostWaiting = 8, LongestQuestion = 32_000;

    /// <summary>A client that stops reading for this long is gone; without a limit it would hold its place in the queue for ever.</summary>
    private static readonly TimeSpan SendLimit = TimeSpan.FromSeconds(30);

    private readonly CancellationTokenSource _session = CancellationTokenSource.CreateLinkedTokenSource(aborted);
    private CancellationToken Closed => _session.Token;

    private readonly IVoiceEngines _voices = services.GetRequiredService<IVoiceEngines>();
    private readonly SpeechTurnDetector? _turns = detector is null ? null : new SpeechTurnDetector(detector, turnEnd);
    private readonly SemaphoreSlim _sending = new(1, 1);
    private readonly List<(string Item, VoiceExchange Turn)> _said = [];
    private readonly List<float> _manual = []; // sound collected while turn detection is off
    private readonly object _lock = new();

    private string _instructions = AudioChatEndpoints.DefaultInstructions, _voice = "";
    private string _eagerness = "auto";
    private bool _detecting = detector is not null, _answerTurns = true, _interruptible = true;
    private string? _question;                 // asked, not answered yet
    private Task _work = Task.CompletedTask;   // turns run one after the other
    private CancellationTokenSource? _answering;
    private Spoken? _last;
    private int _waiting;                      // turns in the queue
    private int _interruptions;                // counts them, so a turn that was queued before one knows

    /// <summary>The latest answer: each sentence sent and where it starts, so it can be cut to what was heard.</summary>
    private sealed class Spoken(string item)
    {
        public readonly string Item = item;
        public readonly List<(string Text, double StartMs)> Sentences = [];
        public double Ms, HeardMs = double.MaxValue;
        public string Heard => string.Join(' ', Sentences.Where(s => s.StartMs < HeardMs).Select(s => s.Text));
    }

    public async Task RunAsync()
    {
        _voice = VoiceChoice.Default(_voices.InstalledVoices);
        await SendAsync("session.created", new() { ["session"] = Describe() });
        var buffer = new byte[64 * 1024];
        using var message = new MemoryStream();
        try
        {
            while (socket.State == WebSocketState.Open)
            {
                message.SetLength(0);
                ValueWebSocketReceiveResult part;
                do
                {
                    part = await socket.ReceiveAsync(buffer.AsMemory(), Closed);
                    if (part.MessageType == WebSocketMessageType.Close) return;
                    message.Write(buffer, 0, part.Count);
                    if (message.Length > LongestMessage)
                    {
                        await socket.CloseAsync(WebSocketCloseStatus.MessageTooBig, "message too big", Closed);
                        return;
                    }
                } while (!part.EndOfMessage);

                string? id = null;
                try
                {
                    using var doc = JsonDocument.Parse(message.GetBuffer().AsMemory(0, (int)message.Length));
                    id = Text(doc.RootElement, "event_id");
                    await HandleAsync(doc.RootElement);
                }
                catch (Exception ex) when (ex is JsonException or FormatException or InvalidDataException or InvalidOperationException or KeyNotFoundException)
                {
                    await ErrorAsync("invalid_request_error", ex is KeyNotFoundException ? "The event lacks a required field." : ex.Message, id);
                }
            }
        }
        catch (Exception ex) when (Left(ex)) { } // the client left
        finally
        {
            await _session.CancelAsync(); // whatever is still waiting is for nobody
            await _work;
            _session.Dispose();
        }
    }

    private async Task HandleAsync(JsonElement e)
    {
        switch (Text(e, "type"))
        {
            case "session.update":
                Update(e.GetProperty("session"));
                await SendAsync("session.updated", new() { ["session"] = Describe() });
                break;
            case "input_audio_buffer.append":
                await ListenAsync(Samples(e.GetProperty("audio").GetString() ?? ""));
                break;
            case "input_audio_buffer.clear":
                _manual.Clear();
                _turns?.Clear();
                await SendAsync("input_audio_buffer.cleared", []);
                break;
            case "input_audio_buffer.commit":
                if (_detecting) throw new InvalidDataException("Turn detection commits the sound itself; set turn_detection to null to do it yourself.");
                if (_manual.Count == 0) throw new InvalidDataException("The input audio buffer is empty.");
                float[] sound = [.. _manual];
                _manual.Clear();
                await HeardAsync(sound, NewId("item"), answer: false);
                break;
            case "conversation.item.create":
                var item = e.GetProperty("item");
                if (Text(item, "type") != "message" || Text(item, "role") != "user")
                    throw new InvalidDataException("Only user messages can be added.");
                string typed = string.Join(' ', item.GetProperty("content").EnumerateArray().Where(c => Text(c, "type") == "input_text").Select(c => Text(c, "text"))).Trim();
                if (typed.Length == 0) throw new InvalidDataException("The message has no input_text.");
                Ask(typed);
                await ItemAsync(NewId("item"), new JsonObject { ["type"] = "input_text", ["text"] = typed });
                break;
            case "response.create":
                Enqueue(AnswerAsync);
                break;
            case "response.cancel":
                Interrupt();
                break;
            case "conversation.item.truncate":
                Cut(e.GetProperty("item_id").GetString()!, e.GetProperty("audio_end_ms").GetDouble());
                break;
            case var other:
                throw new InvalidDataException($"The event type '{other}' is not supported.");
        }
    }

    // ---- listening -------------------------------------------------------------------------------------------------------------------------

    private async Task ListenAsync(float[] samples)
    {
        if (!_detecting)
        {
            if (_manual.Count + samples.Length > SpeechTurnDetector.LongestTurnMs * (SpeechTurnDetector.Rate / 1000))
                throw new InvalidDataException("The input audio buffer is full; commit or clear it.");
            _manual.AddRange(samples);
            return;
        }
        foreach (var turn in _turns!.Push(samples))
        {
            if (turn.Audio is null)
            {
                _item = NewId("item");
                if (_interruptible) Interrupt();
                await SendAsync("input_audio_buffer.speech_started", new() { ["item_id"] = _item, ["audio_start_ms"] = turn.AtMs });
                continue;
            }
            await SendAsync("input_audio_buffer.speech_stopped", new() { ["item_id"] = _item, ["audio_end_ms"] = turn.AtMs });
            await HeardAsync(turn.Audio, _item, _answerTurns);
        }
    }

    private string _item = "";

    /// <summary>A finished turn: transcribed after the turns before it, then answered.</summary>
    private async Task HeardAsync(float[] sound, string item, bool answer)
    {
        await SendAsync("input_audio_buffer.committed", new() { ["item_id"] = item });
        Enqueue(async interruptions =>
        {
            string words = AudioChatEndpoints.HasSound(sound) ? _voices.Transcribe(sound, SpeechTurnDetector.Rate) : "";
            if (!AudioChatEndpoints.HasSpeech(words)) words = "";
            await ItemAsync(item, new JsonObject { ["type"] = "input_audio", ["transcript"] = words });
            await SendAsync("conversation.item.input_audio_transcription.completed",
                new() { ["item_id"] = item, ["content_index"] = 0, ["transcript"] = words });
            if (words.Length > 0) Ask(words);
            // A cough while the model was thinking stopped the answer; the question is still there and still wants one.
            lock (_lock) if (_question is null) return;
            // Someone who has started talking again is not finished: what they say next is added to this question.
            lock (_lock) if (interruptions != _interruptions) return;
            if (answer) await AnswerAsync(interruptions);
        });
    }

    private void Ask(string words)
    {
        lock (_lock)
        {
            if ((_question?.Length ?? 0) + words.Length > LongestQuestion) throw new InvalidDataException("The question is too long.");
            _question = Join(_question, words);
        }
    }

    // ---- answering -------------------------------------------------------------------------------------------------------------------------

    private void Enqueue(Func<int, Task> turn)
    {
        lock (_lock)
        {
            if (_waiting >= MostWaiting) throw new InvalidDataException("Too many turns are waiting for an answer.");
            _waiting++;
            _work = After(_work, turn, _interruptions);
        }

        async Task After(Task before, Func<int, Task> next, int interruptions)
        {
            await before;
            await Task.Yield();
            try
            {
                if (!Closed.IsCancellationRequested) await Task.Run(() => next(interruptions));
            }
            catch (Exception ex) when (Left(ex)) { }
            catch (Exception ex) when (ex is TranscriptionModelUnavailableException or SpeechModelUnavailableException)
            {
                await ErrorAsync("model_not_installed", ex.Message, null);
            }
            catch (InvalidDataException ex)
            {
                await ErrorAsync("invalid_request_error", ex.Message, null);
            }
            catch (Exception ex)
            {
                services.GetService<ILoggerFactory>()?.CreateLogger<RealtimeVoiceSession>().LogError(ex, "A voice turn failed.");
                await ErrorAsync("server_error", "The turn failed; the server log says why.", null);
            }
            finally { lock (_lock) _waiting--; }
        }
    }

    private void Interrupt()
    {
        lock (_lock)
        {
            _interruptions++;
            _answering?.Cancel();
        }
    }

    private async Task AnswerAsync(int interruptions)
    {
        string? question;
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(Closed);
        lock (_lock)
        {
            question = _question;
            _question = null; // taken: what is asked from here on is the next question
            if (question is not null) _answering = stop;
            if (interruptions != _interruptions) stop.Cancel(); // stopped before it began
        }
        if (question is null)
        {
            await ErrorAsync("invalid_request_error", "There is nothing to answer yet.", null);
            return;
        }
        string response = NewId("resp"), item = NewId("item");
        string voice = _voice; // one voice for the whole answer, whatever the session is told meanwhile
        var spoken = new Spoken(item);
        string status = "completed";
        JsonObject Where() => new() { ["response_id"] = response, ["item_id"] = item, ["output_index"] = 0, ["content_index"] = 0 };
        JsonObject Item(string state) => new()
        {
            ["id"] = item, ["object"] = "realtime.item", ["type"] = "message", ["role"] = "assistant", ["status"] = state,
            ["content"] = new JsonArray(new JsonObject { ["type"] = "output_audio", ["transcript"] = spoken.Heard }),
        };
        JsonObject Response(string state) => new()
        {
            ["id"] = response, ["object"] = "realtime.response", ["status"] = state,
            ["status_details"] = state == "cancelled" ? new JsonObject { ["type"] = "cancelled", ["reason"] = "turn_detected" } : null,
            ["output"] = state == "in_progress" ? new JsonArray() : new JsonArray(Item(state == "completed" ? "completed" : "incomplete")),
        };
        try
        {
            await SendAsync("response.created", new() { ["response"] = Response("in_progress") });
            await SendAsync("response.output_item.added", new() { ["response_id"] = response, ["output_index"] = 0, ["item"] = Item("in_progress") });
            var added = Where();
            added["part"] = new JsonObject { ["type"] = "audio", ["transcript"] = "" };
            await SendAsync("response.content_part.added", added);
            try
            {
                lock (_lock) _last = spoken;
                await foreach (string sentence in SentencesAsync(question, stop.Token))
                {
                    if (_voices.Streams(voice))
                    {
                        bool sent = false;
                        await foreach (float[] samples in SpeakPiecesAsync(sentence, voice, spoken.Sentences.Count == 0,
                            sentence[^1] is ',' or ';' or ':', stop.Token))
                        {
                            stop.Token.ThrowIfCancellationRequested();
                            if (!sent)
                            {
                                lock (_lock) spoken.Sentences.Add((sentence, spoken.Ms));
                                var transcript = Where();
                                transcript["delta"] = spoken.Sentences.Count == 1 ? sentence : " " + sentence;
                                await SendAsync("response.output_audio_transcript.delta", transcript, stop.Token);
                                sent = true;
                            }
                            foreach (float[] chunk in samples.Chunk(SpeechTurnDetector.Rate / 2))
                            {
                                var sound = Where();
                                sound["delta"] = Pcm(chunk).Single();
                                await SendAsync("response.output_audio.delta", sound, stop.Token);
                                lock (_lock) spoken.Ms += chunk.Length * 1000.0 / SpeechTurnDetector.Rate;
                            }
                        }
                        continue;
                    }
                    var clip = _voices.Speak(sentence, voice);
                    float[] speech = WithoutPauses(Sound(clip.Wav), spoken.Sentences.Count == 0, sentence[^1] is ',' or ';' or ':');
                    stop.Token.ThrowIfCancellationRequested(); // the voice cannot stop inside a sentence, so one that is no longer wanted is dropped here
                    lock (_lock)
                    {
                        spoken.Sentences.Add((sentence, spoken.Ms));
                        spoken.Ms += speech.Length * 1000.0 / SpeechTurnDetector.Rate;
                    }
                    var words = Where();
                    words["delta"] = spoken.Sentences.Count == 1 ? sentence : " " + sentence;
                    await SendAsync("response.output_audio_transcript.delta", words);
                    foreach (string piece in Pcm(speech))
                    {
                        stop.Token.ThrowIfCancellationRequested();
                        var sound = Where();
                        sound["delta"] = piece;
                        await SendAsync("response.output_audio.delta", sound, stop.Token);
                    }
                }
            }
            catch (OperationCanceledException) when (!Closed.IsCancellationRequested) { status = "cancelled"; }
            catch (Exception) { status = "failed"; throw; }
        }
        finally
        {
            lock (_lock)
            {
                _answering = null;
                if (spoken.Heard.Length > 0)
                {
                    _said.Add((item, new VoiceExchange(question, spoken.Heard)));
                    VoiceConversations.Trim(_said, s => s.Turn);
                }
                // Nothing was heard yet: the question stays, and what was asked since is added to it. An empty answer is final; another try would be too.
                else if (status != "completed") _question = _question is null ? question : Join(question, _question);
            }
            if (!Closed.IsCancellationRequested)
            {
                await SendAsync("response.output_audio.done", Where());
                var words = Where();
                words["transcript"] = spoken.Heard;
                await SendAsync("response.output_audio_transcript.done", words);
                await SendAsync("response.output_item.done", new() { ["response_id"] = response, ["output_index"] = 0, ["item"] = Item(status == "completed" ? "completed" : "incomplete") });
                await SendAsync("response.done", new() { ["response"] = Response(status) });
            }
        }
    }

    private async IAsyncEnumerable<float[]> SpeakPiecesAsync(string sentence, string voice, bool trimStart, bool trimEnd,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct)
    {
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var channel = Channel.CreateBounded<float[]>(new BoundedChannelOptions(4) { SingleReader = true, SingleWriter = true });
        Task worker = Task.Run(() =>
        {
            try
            {
                _voices.Speak(sentence, voice, piece =>
                {
                    if (stop.IsCancellationRequested) return false;
                    try { channel.Writer.WriteAsync(piece, stop.Token).AsTask().GetAwaiter().GetResult(); return true; }
                    catch (OperationCanceledException) { return false; }
                });
                channel.Writer.TryComplete();
            }
            catch (Exception ex) { channel.Writer.TryComplete(ex); }
        });
        var quiet = new QuietEnds(trimStart, trimEnd);
        try
        {
            await foreach (float[] frame in channel.Reader.ReadAllAsync(ct))
            {
                float[] output = quiet.Push(frame);
                if (output.Length > 0) yield return output;
            }
            float[] tail = quiet.Finish();
            if (tail.Length > 0) yield return tail;
        }
        finally
        {
            stop.Cancel();
            await worker.ConfigureAwait(false);
        }
    }

    /// <summary>The chat model's answer, sentence by sentence, through the same path as <c>/v1/chat/completions</c>.</summary>
    private async IAsyncEnumerable<string> SentencesAsync(string question, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct)
    {
        var gate = services.GetRequiredService<RequestConcurrencyGate>();
        if (!gate.TryEnter()) throw new InvalidOperationException("The inference queue is full.");
        try
        {
            VoiceExchange[] before;
            lock (_lock) before = [.. _said.Select(s => s.Turn)];
            var channel = Channel.CreateUnbounded<string>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
            var tap = new SentenceTap(channel.Writer);
            var http = new DefaultHttpContext { RequestServices = services, RequestAborted = ct };
            http.Response.Body = tap;
            var request = AudioChatEndpoints.BuildChatRequest(question, stream: true, before, _instructions);
            var chat = Task.Run(async () =>
            {
                try
                {
                    await OpenAiEndpoints.ExecuteChatAsync(http, request, services.GetRequiredService<IInferenceService>(),
                        services.GetRequiredService<ServerMetrics>(), services.GetRequiredService<IOptions<OpenTailStingrayServerOptions>>());
                }
                finally { tap.Complete(); }
            }, CancellationToken.None);
            try
            {
                await foreach (string sentence in channel.Reader.ReadAllAsync(ct)) yield return sentence;
            }
            finally
            {
                try { await chat; } // the model has stopped before the next turn starts
                catch (OperationCanceledException) { }
            }
            ct.ThrowIfCancellationRequested();
            if (http.Response.StatusCode != StatusCodes.Status200OK) throw new InvalidOperationException($"The chat model refused the turn ({http.Response.StatusCode}).");
        }
        finally { gate.Exit(); }
    }

    /// <summary>The client stopped playing here: the rest was never heard, so it is not part of the conversation.</summary>
    private void Cut(string item, double heardMs)
    {
        lock (_lock)
        {
            if (_last is not { } last || last.Item != item) return;
            last.HeardMs = heardMs;
            int at = _said.FindIndex(s => s.Item == item);
            if (at < 0) return; // still being given, or nothing of it was heard
            if (last.Heard.Length > 0) _said[at] = (item, _said[at].Turn with { Answer = last.Heard });
            else _said.RemoveAt(at);
        }
    }

    // ---- the session -----------------------------------------------------------------------------------------------------------------------

    private void Update(JsonElement session)
    {
        // The voice is checked first, so an update that is refused for it changes nothing.
        if (session.TryGetProperty("audio", out var sides) && sides.TryGetProperty("output", out var side)
            && side.TryGetProperty("voice", out var named) && named.ValueKind != JsonValueKind.Null)
        {
            var installed = _voices.InstalledVoices;
            string name = named.ValueKind == JsonValueKind.String ? named.GetString()! : named.GetRawText();
            _voice = installed.Contains(name) ? name : throw new InvalidDataException(VoiceChoice.Refusal(name, installed));
        }
        if (Text(session, "instructions") is { } instructions) _instructions = instructions;
        if (!session.TryGetProperty("audio", out var audio)) return;
        if (audio.TryGetProperty("output", out var output))
        {
            CheckFormat(output);
        }
        if (!audio.TryGetProperty("input", out var input)) return;
        CheckFormat(input);
        if (!input.TryGetProperty("turn_detection", out var detection)) return;
        if (detection.ValueKind == JsonValueKind.Null)
        {
            _detecting = false;
            return;
        }
        string? type = Text(detection, "type");
        if (type is not (null or "server_vad" or "semantic_vad")) throw new InvalidDataException($"The turn detection '{type}' is not supported; use server_vad or semantic_vad.");
        if (_turns is null) throw new InvalidDataException(NoDetector);
        var now = _turns.Settings;
        bool wasSemantic = now.AskAfterMs > 0, semantic = type is null ? wasSemantic : type == "semantic_vad";
        if (semantic && !_turns.HearsTheEnd) throw new InvalidDataException(NoTurnEnd);
        string eagerness = Text(detection, "eagerness") ?? _eagerness;
        // How long someone may pause in the middle of a sentence: the limits of the OpenAI API.
        int patience = eagerness switch { "low" => 8000, "medium" or "auto" => 4000, "high" => 2000, _ => throw new InvalidDataException($"The eagerness '{eagerness}' is not supported; use low, medium, high or auto.") };
        _eagerness = eagerness;
        _turns.Settings = new TurnSettings(
            Math.Clamp(Number(detection, "threshold", now.Threshold), 0.05f, 0.99f),
            (int)Math.Clamp(Number(detection, "prefix_padding_ms", now.PrefixMs), 0, 2000),
            semantic ? patience : (int)Math.Clamp(Number(detection, "silence_duration_ms", wasSemantic ? TurnSettings.Default.SilenceMs : now.SilenceMs), 100, 5000),
            semantic ? AskAfterMs : 0);
        if (detection.TryGetProperty("create_response", out var create)) _answerTurns = create.GetBoolean();
        if (detection.TryGetProperty("interrupt_response", out var interrupt)) _interruptible = interrupt.GetBoolean();
        _detecting = true;
    }

    internal const string NoDetector = "Turn detection needs the Silero voice detector (silero_vad.onnx). Put it in the models folder or set STINGRAY_SILERO_VAD_PATH.";

    internal const string NoTurnEnd = "The turn detection semantic_vad needs Smart Turn (smart-turn-v3.2-f32.gguf). Put it in the models folder or set STINGRAY_SMART_TURN_PATH.";

    /// <summary>A pause between two words is shorter than this, so Smart Turn is not asked in every one of them.</summary>
    private const int AskAfterMs = 200;

    private static void CheckFormat(JsonElement side)
    {
        if (side.TryGetProperty("format", out var format)
            && (Text(format, "type") is not (null or "audio/pcm") || Number(format, "rate", SpeechTurnDetector.Rate) != SpeechTurnDetector.Rate))
            throw new InvalidDataException("Only audio/pcm at 24000 Hz is supported.");
    }

    private JsonObject Describe()
    {
        static JsonObject Format() => new() { ["type"] = "audio/pcm", ["rate"] = SpeechTurnDetector.Rate };
        var settings = _turns?.Settings ?? default;
        return new()
        {
            ["type"] = "realtime",
            ["object"] = "realtime.session",
            ["instructions"] = _instructions,
            ["audio"] = new JsonObject
            {
                ["input"] = new JsonObject
                {
                    ["format"] = Format(),
                    ["turn_detection_types"] = _turns is null ? [] : _turns.HearsTheEnd ? ["server_vad", "semantic_vad"] : new JsonArray("server_vad"), // ours: what this server can do
                    ["turn_detection"] = !_detecting ? null : settings.AskAfterMs > 0 ? new JsonObject
                    {
                        ["type"] = "semantic_vad", ["eagerness"] = _eagerness, ["create_response"] = _answerTurns, ["interrupt_response"] = _interruptible,
                    }
                    : new JsonObject
                    {
                        ["type"] = "server_vad", ["threshold"] = settings.Threshold, ["prefix_padding_ms"] = settings.PrefixMs,
                        ["silence_duration_ms"] = settings.SilenceMs, ["create_response"] = _answerTurns, ["interrupt_response"] = _interruptible,
                    },
                },
                ["output"] = new JsonObject { ["format"] = Format(), ["voice"] = _voice },
            },
        };
    }

    // ---- messages --------------------------------------------------------------------------------------------------------------------------

    private async Task ItemAsync(string id, JsonObject content)
    {
        foreach (string type in new[] { "conversation.item.added", "conversation.item.done" })
            await SendAsync(type, new()
            {
                ["item"] = new JsonObject
                {
                    ["id"] = id, ["object"] = "realtime.item", ["type"] = "message", ["role"] = "user", ["status"] = "completed",
                    ["content"] = new JsonArray(content.DeepClone()),
                },
            });
    }

    private Task ErrorAsync(string type, string message, string? clientEvent) =>
        SendAsync("error", new() { ["error"] = new JsonObject { ["type"] = type, ["code"] = null, ["message"] = message, ["param"] = null, ["event_id"] = clientEvent } });

    /// <param name="unlessStopped">Checked once it is this message's turn, so no sound follows the news that someone started talking.</param>
    private async Task SendAsync(string type, JsonObject body, CancellationToken unlessStopped = default)
    {
        body["type"] = type;
        body["event_id"] = NewId("event");
        byte[] bytes = Encoding.UTF8.GetBytes(body.ToJsonString());
        try
        {
            await _sending.WaitAsync(Closed);
            try
            {
                if (unlessStopped.IsCancellationRequested || socket.State != WebSocketState.Open) return;
                using var limit = CancellationTokenSource.CreateLinkedTokenSource(Closed);
                limit.CancelAfter(SendLimit);
                await socket.SendAsync(bytes.AsMemory(), WebSocketMessageType.Text, true, limit.Token);
            }
            finally { _sending.Release(); }
        }
        catch (Exception ex) when (Left(ex)) // the client left, or stopped reading
        {
            try { await _session.CancelAsync(); }
            catch (ObjectDisposedException) { }
        }
    }

    private static bool Left(Exception ex) => ex is WebSocketException or OperationCanceledException or IOException or ObjectDisposedException;

    private static string NewId(string kind) => kind + "_" + Guid.NewGuid().ToString("N");
    private static string Join(string? a, string b) => string.IsNullOrEmpty(a) ? b : a + " " + b;

    private static string? Text(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static float Number(JsonElement e, string name, float otherwise) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetSingle() : otherwise;

    /// <summary>Base64 of 16-bit little-endian mono PCM.</summary>
    internal static float[] Samples(string base64)
    {
        byte[] bytes = Convert.FromBase64String(base64);
        if (bytes.Length % 2 != 0) throw new InvalidDataException("The audio is not 16-bit PCM.");
        var pcm = MemoryMarshal.Cast<byte, short>(bytes);
        var samples = new float[pcm.Length];
        for (int i = 0; i < samples.Length; i++) samples[i] = pcm[i] / 32768f;
        return samples;
    }

    /// <summary>A spoken WAV as samples at 24 kHz.</summary>
    private static float[] Sound(byte[] wav)
    {
        using var stream = new MemoryStream(wav);
        var (samples, rate, _) = WavReader.ReadWav(stream);
        if (rate != SpeechTurnDetector.Rate) samples = AudioResampler.Resample(samples, rate, SpeechTurnDetector.Rate);
        return samples;
    }

    /// <summary>
    /// Voices leave a third to half a second of quiet at both ends of a clip. At the start of an answer that only delays it (<paramref name="start"/>), and
    /// after a piece that ends inside its sentence it doubles the pause (<paramref name="end"/>). All but 50 ms of it is taken off there.
    /// </summary>
    internal static float[] WithoutPauses(float[] samples, bool start, bool end)
    {
        const int keep = SpeechTurnDetector.Rate / 20;
        float quiet = samples.Length == 0 ? 0 : 0.01f * Math.Abs(System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(samples));
        int first = Array.FindIndex(samples, x => Math.Abs(x) > quiet), last = Array.FindLastIndex(samples, x => Math.Abs(x) > quiet);
        if (first < 0) return samples; // no sound at all
        int from = start ? Math.Max(0, first - keep) : 0, to = end ? Math.Min(samples.Length, last + 1 + keep) : samples.Length;
        return samples[from..to];
    }

    /// <summary>Samples as base64 PCM, in pieces of half a second so an interruption takes effect quickly.</summary>
    private static IEnumerable<string> Pcm(float[] samples)
    {
        foreach (float[] piece in samples.Chunk(SpeechTurnDetector.Rate / 2))
        {
            var pcm = new short[piece.Length];
            for (int i = 0; i < pcm.Length; i++) pcm[i] = (short)Math.Clamp(piece[i] * 32767f, -32768f, 32767f);
            yield return Convert.ToBase64String(MemoryMarshal.AsBytes(pcm.AsSpan()));
        }
    }
}
