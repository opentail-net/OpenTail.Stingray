using System.Buffers.Binary;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading.Channels;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Server.Voice;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>Streams detected speech turns from a 24 kHz mono PCM WebSocket to the installed recognizer.</summary>
internal static class StreamingTranscriptionEndpoint
{
    internal static void Map(IEndpointRouteBuilder app) =>
        app.MapGet("/v1/audio/transcriptions/stream", (RequestDelegate)HandleAsync);

    private static async Task HandleAsync(HttpContext ctx)
    {
        if (!ctx.WebSockets.IsWebSocketRequest) { ctx.Response.StatusCode = 426; return; }
        if (!RealtimeEndpoints.FromThisServer(ctx.Request)) { ctx.Response.StatusCode = 403; return; }
        var vad = ctx.RequestServices.GetRequiredService<VoiceDetectors>().Open();
        if (vad is null) { ctx.Response.StatusCode = 503; await ctx.Response.WriteAsync(RealtimeVoiceSession.NoDetector); return; }
        var provider = ctx.RequestServices.GetRequiredService<IWhisperPipelineProvider>();
        using var socket = await ctx.WebSockets.AcceptWebSocketAsync();
        using var lifetime = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
        var ct = lifetime.Token;
        using var sending = new SemaphoreSlim(1);
        var detector = new SpeechTurnDetector(vad);
        var workers = new List<Task>();
        Channel<ReadOnlyMemory<float>>? current = null;
        int nextTurn = 0, currentId = 0;

        async Task SendAsync(JsonObject message)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(message.ToJsonString());
            await sending.WaitAsync(ct);
            try { await socket.SendAsync(bytes.AsMemory(), WebSocketMessageType.Text, true, ct); }
            finally { sending.Release(); }
        }

        async Task RecognizeAsync(ChannelReader<ReadOnlyMemory<float>> input, int id)
        {
            try
            {
                using var pipeline = provider.Create(provider.VoiceModel);
                var request = new SpeechToTextRequest { AudioSamples = [], SampleRate = SpeechTurnDetector.Rate, EnableTimestamps = true };
                var text = new List<string>();
                await foreach (var segment in pipeline.TranscribeStreamAsync(input.ReadAllAsync(ct), request, ct))
                {
                    if (string.IsNullOrWhiteSpace(segment.Text)) continue;
                    text.Add(segment.Text.Trim());
                    await SendAsync(new() { ["type"] = "transcription.delta", ["turn_id"] = id, ["text"] = segment.Text,
                        ["start_ms"] = segment.Start.TotalMilliseconds, ["end_ms"] = segment.End.TotalMilliseconds });
                }
                await SendAsync(new() { ["type"] = "transcription.completed", ["turn_id"] = id, ["text"] = string.Join(' ', text) });
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested) { }
            catch (Exception ex) when (ex is not (WebSocketException or IOException))
            {
                if (!ct.IsCancellationRequested)
                    await SendAsync(new() { ["type"] = "transcription.error", ["turn_id"] = id,
                        ["message"] = ex is TranscriptionModelUnavailableException ? ex.Message : "Transcription failed." });
            }
        }

        async Task ProcessAsync(List<TurnStreamEvent> events)
        {
            foreach (var e in events)
            {
                if (e.Kind == TurnStreamKind.Start)
                {
                    workers.RemoveAll(t => t.IsCompletedSuccessfully);
                    if (workers.Count >= 4) throw new InvalidDataException("Too many transcription turns are pending.");
                    currentId = ++nextTurn;
                    current = Channel.CreateBounded<ReadOnlyMemory<float>>(new BoundedChannelOptions(4096)
                        { SingleReader = true, SingleWriter = true, FullMode = BoundedChannelFullMode.Wait });
                    await SendAsync(new() { ["type"] = "speech.started", ["turn_id"] = currentId, ["audio_ms"] = e.AtMs });
                    var reader = current.Reader;
                    int id = currentId;
                    workers.Add(Task.Run(() => RecognizeAsync(reader, id), ct));
                }
                else if (e.Kind == TurnStreamKind.Audio)
                {
                    if (current is null || !current.Writer.TryWrite(e.Audio!))
                        throw new InvalidDataException("The transcription buffer is full.");
                }
                else
                {
                    await SendAsync(new() { ["type"] = "speech.stopped", ["turn_id"] = currentId, ["audio_ms"] = e.AtMs });
                    current?.Writer.TryComplete();
                    current = null;
                }
            }
        }

        try
        {
            await SendAsync(new() { ["type"] = "session.created", ["sample_rate"] = SpeechTurnDetector.Rate, ["format"] = "pcm16le" });
            var buffer = new byte[65536];
            using var message = new MemoryStream();
            while (socket.State == WebSocketState.Open)
            {
                message.SetLength(0);
                ValueWebSocketReceiveResult part;
                do
                {
                    part = await socket.ReceiveAsync(buffer.AsMemory(), ct);
                    if (part.MessageType == WebSocketMessageType.Close) return;
                    message.Write(buffer, 0, part.Count);
                    if (message.Length > buffer.Length) throw new InvalidDataException("Messages may contain at most 65536 bytes.");
                } while (!part.EndOfMessage);
                var events = new List<TurnStreamEvent>();
                if (part.MessageType == WebSocketMessageType.Text)
                {
                    if (Encoding.UTF8.GetString(message.GetBuffer(), 0, (int)message.Length).Trim() != "finish")
                        throw new InvalidDataException("Send binary PCM or the text message 'finish'.");
                    detector.FinishStream(events.Add);
                    await ProcessAsync(events);
                    await Task.WhenAll(workers);
                    await SendAsync(new() { ["type"] = "session.finished" });
                    break;
                }
                if ((message.Length & 1) != 0) throw new InvalidDataException("PCM messages must contain whole 16-bit samples.");
                var samples = new float[message.Length / 2];
                for (int i = 0; i < samples.Length; i++)
                    samples[i] = BinaryPrimitives.ReadInt16LittleEndian(message.GetBuffer().AsSpan(i * 2, 2)) / 32768f;
                detector.Push(samples, events.Add);
                await ProcessAsync(events);
            }
        }
        catch (InvalidDataException ex)
        {
            if (socket.State == WebSocketState.Open) await SendAsync(new() { ["type"] = "session.error", ["message"] = ex.Message });
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested) { }
        catch (WebSocketException) { }
        catch (IOException) { }
        finally
        {
            await lifetime.CancelAsync();
            current?.Writer.TryComplete();
            try { await Task.WhenAll(workers); } catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or IOException) { }
            if (socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
            {
                try { await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, CancellationToken.None); }
                catch (Exception ex) when (ex is WebSocketException or IOException or ObjectDisposedException) { }
            }
        }
    }
}
