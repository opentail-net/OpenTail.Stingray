using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading.Channels;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Whisper;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// <c>POST /v1/audio/chat</c> (plan 3.2): one round trip for a voice client. A WAV upload is transcribed by Parakeet v3
/// when it is installed, else by the catalog's default transcription model, the transcript is answered by the same chat path as <c>/v1/chat/completions</c>
/// (thinking off, short answers), and the answer is spoken with the voice named in <c>voice</c> (else the first installed one). The response is JSON with the transcript,
/// the reply and the speech as base64 WAV. The clients that chain the routes themselves keep using them.
/// </summary>
internal static class AudioChatEndpoints
{
    /// <summary>Longest reply, in tokens. Short, because the reply is spoken (plan 3.2).</summary>
    internal const int ReplyMaxTokens = 256;

    /// <summary>What the model is told unless the client sends its own instructions: an answer that is heard should not be written like a page, nor be as long as one.</summary>
    internal const string DefaultInstructions =
        "Your answers are spoken aloud. Answer in one to three short, plain sentences, and say more only when asked to. No lists, headings, markup or emoji.";

    internal static async Task HandleAsync(
        HttpContext ctx,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options)
    {
        if (!ctx.Request.HasFormContentType)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error",
                "Send multipart/form-data with a WAV file in the 'file' field.");
            return;
        }

        var form = await ctx.Request.ReadFormAsync(ctx.RequestAborted);
        string? conversationId = form["conversation_id"].FirstOrDefault();
        if (conversationId?.Length > VoiceConversations.MaxIdLength)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error",
                $"'conversation_id' may have at most {VoiceConversations.MaxIdLength} characters.");
            return;
        }

        // The voice is settled before any model runs, and is the same for the whole answer.
        var voices = ctx.RequestServices.GetRequiredService<IVoiceEngines>();
        var installed = voices.InstalledVoices;
        string voice = form["voice"].FirstOrDefault()?.Trim() ?? "";
        if (voice.Length == 0) voice = VoiceChoice.Default(installed);
        else if (!installed.Contains(voice))
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error", VoiceChoice.Refusal(voice, installed));
            return;
        }

        // Sent empty, the field means no instructions at all.
        string instructions = form["instructions"].FirstOrDefault() ?? DefaultInstructions;

        // 1. The question: typed, or spoken and transcribed.
        string? typed = form["text"].FirstOrDefault()?.Trim();
        var stage = Stopwatch.StartNew();
        string? transcript;
        if (string.IsNullOrEmpty(typed)) transcript = await ListenAsync(ctx, form, voices);
        else if (form.Files.GetFile("file") is null) transcript = typed;
        else
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error", "Send 'file' or 'text', not both.");
            return;
        }
        if (transcript is null) return; // the reason has been written
        double transcribeSeconds = stage.Elapsed.TotalSeconds;

        var conversations = ctx.RequestServices.GetRequiredService<VoiceConversations>();
        using var turn = await conversations.BeginAsync(ctx.Request.Headers.Authorization.ToString() + ctx.Request.Headers["x-api-key"], conversationId, ctx.RequestAborted);

        // Streamed (plan 3.3): each sentence is spoken and sent as soon as the model finishes it.
        if (string.Equals(form["stream"].ToString(), "true", StringComparison.OrdinalIgnoreCase))
        {
            await StreamAnswerAsync(ctx, transcript, turn, instructions, inferenceService, metrics, options, voices, voice);
            return;
        }

        // 2. Answer through the chat path. ExecuteChatAsync writes its response to ctx.Response, so the body is captured here and
        // read back. That keeps one chat path (templates, thinking flags, collections, tools) for both routes.
        var chatRequest = BuildChatRequest(transcript, stream: false, turn.Before, instructions);

        stage.Restart();
        var original = ctx.Response.Body;
        using var captured = new MemoryStream();
        ctx.Response.Body = captured;
        try
        {
            await OpenAiEndpoints.ExecuteChatAsync(ctx, chatRequest, inferenceService, metrics, options);
        }
        finally
        {
            ctx.Response.Body = original;
        }

        captured.Position = 0;
        if (ctx.Response.StatusCode != StatusCodes.Status200OK)
        {
            // The chat refused the turn (its own error body and status are passed through unchanged).
            ctx.Response.ContentLength = captured.Length;
            await captured.CopyToAsync(original, ctx.RequestAborted);
            return;
        }
        string reply;
        using (var doc = JsonDocument.Parse(captured))
        {
            reply = doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString() ?? string.Empty;
        }

        double replySeconds = stage.Elapsed.TotalSeconds;
        stage.Restart();

        // 3. Speak the reply.
        VoiceClip clip;
        try
        {
            clip = voices.Speak(reply, voice);
        }
        catch (SpeechModelUnavailableException ex)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status503ServiceUnavailable, "model_not_installed", ex.Message);
            return;
        }
        ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = clip.Seconds;
        turn.Remember(transcript, reply);

        var body = new AudioChatResponse(
            ConversationId: conversationId,
            Transcript: transcript,
            Reply: reply,
            AudioFormat: "wav",
            AudioBase64: Convert.ToBase64String(clip.Wav),
            Timings: new AudioChatTimings(
                Transcribe: Math.Round(transcribeSeconds, 3),
                Reply: Math.Round(replySeconds, 3),
                Speak: Math.Round(stage.Elapsed.TotalSeconds, 3)));
        ctx.Response.ContentLength = null;
        ctx.Response.StatusCode = StatusCodes.Status200OK;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(JsonSerializer.Serialize(body, OpenTailStingrayJsonContext.Default.AudioChatResponse), ctx.RequestAborted);
    }

    /// <summary>The words of the uploaded WAV; null when there are none or it cannot be read, with the reason written as the response.</summary>
    private static async Task<string?> ListenAsync(HttpContext ctx, IFormCollection form, IVoiceEngines voices)
    {
        var file = form.Files.GetFile("file");
        if (file is null || file.Length == 0)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error", "'file' (a WAV upload) or 'text' is required.");
            return null;
        }

        float[] samples;
        int sampleRate;
        try
        {
            using var stream = file.OpenReadStream();
            var decoded = WavReader.ReadWav(stream);
            samples = decoded.Samples;
            sampleRate = decoded.SampleRate;
        }
        catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error",
                $"'file' is not a valid WAV file: {ex.Message}");
            return null;
        }
        if (samples.Length == 0)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error", "'file' contains no audio.");
            return null;
        }

        // Silence is refused before any model runs: Whisper writes words for it (an all-zero clip comes back as "you").
        if (!HasSound(samples))
        {
            await WriteErrorAsync(ctx, StatusCodes.Status422UnprocessableEntity, "no_speech", "No speech was recognised in the file.");
            return null;
        }

        ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = (double)samples.Length / sampleRate;

        // A model that is not installed is a 503 that says so.
        string transcript;
        try
        {
            transcript = voices.Transcribe(samples, sampleRate);
        }
        catch (TranscriptionModelUnavailableException ex)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status503ServiceUnavailable, "model_not_installed", ex.Message);
            return null;
        }
        if (!HasSpeech(transcript))
        {
            await WriteErrorAsync(ctx, StatusCodes.Status422UnprocessableEntity, "no_speech", "No speech was recognised in the file.");
            return null;
        }
        return transcript;
    }

    /// <summary>The chat turn for a transcript: what was said before, the user's words, thinking off, short answers.</summary>
    internal static ChatCompletionRequest BuildChatRequest(string transcript, bool stream, IReadOnlyList<VoiceExchange>? before = null, string? instructions = null) =>
        new(
            Model: null,
            Messages:
            [
                .. string.IsNullOrWhiteSpace(instructions) ? Array.Empty<OaiMessage>() : [Say("system", instructions)],
                .. (before ?? []).SelectMany(e => new[] { Say("user", e.Question), Say("assistant", e.Answer) }),
                Say("user", transcript),
            ],
            MaxTokens: ReplyMaxTokens,
            Temperature: 0f,
            TopP: null,
            Stream: stream,
            LogitBias: null,
            ResponseFormat: null,
            EnableThinking: false);

    private static OaiMessage Say(string role, string text) => new(Role: role, Content: JsonSerializer.SerializeToElement(text));

    /// <summary>
    /// The streamed voice turn (plan 3.3). The chat runs in its own task and writes its SSE frames into a <see cref="SentenceTap"/>,
    /// which hands each finished sentence to this loop. The loop is the only writer of the client's response: it speaks each sentence
    /// and sends it as a <c>sentence</c> event, then <c>done</c>. The transcript event is written with the first event, so a chat
    /// that is refused before it writes anything can still answer with its status.
    /// </summary>
    private static async Task StreamAnswerAsync(
        HttpContext ctx,
        string transcript,
        VoiceConversations.Turn turn,
        string instructions,
        IInferenceService inferenceService,
        ServerMetrics metrics,
        IOptions<OpenTailStingrayServerOptions> options,
        IVoiceEngines voices,
        string voice)
    {
        var channel = Channel.CreateUnbounded<string>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        var tap = new SentenceTap(channel.Writer);
        var chatRequest = BuildChatRequest(transcript, stream: true, turn.Before, instructions);
        var client = ctx.Response.Body;
        var ct = ctx.RequestAborted;

        ctx.Response.Body = tap;
        Task chat = Task.Run(async () =>
        {
            try
            {
                await OpenAiEndpoints.ExecuteChatAsync(ctx, chatRequest, inferenceService, metrics, options);
            }
            finally
            {
                tap.Complete();
            }
        }, ct);

        bool started = false;
        int sentences = 0;
        string? failure = null;
        var sent = new StringBuilder();
        bool finished = false;
        try
        {
            await foreach (string sentence in channel.Reader.ReadAllAsync(ct))
            {
                if (!started)
                {
                    started = true;
                    ctx.Response.ContentType = "text/event-stream";
                    ctx.Response.Headers.CacheControl = "no-cache";
                    await WriteEventAsync(client, "transcript", new VoiceTranscriptEvent(transcript), ct);
                }
                VoiceClip clip;
                try
                {
                    clip = voices.Speak(sentence, voice);
                }
                catch (SpeechModelUnavailableException ex)
                {
                    failure = ex.Message;
                    break;
                }
                await WriteEventAsync(client, "sentence",
                    new VoiceSentenceEvent(sentences++, sentence, Convert.ToBase64String(clip.Wav), clip.Seconds), ct);
                sent.Append(sentence).Append(' ');
            }
            finished = failure is null;
        }
        finally
        {
            // The chat ends even when the loop stops early (a closed request cancels it), so its task is awaited and the body restored. An answer
            // the listener interrupted is remembered as far as it was sent.
            try { await chat; }
            catch (Exception) when (!finished) { } // the loop's own exception says why
            finally
            {
                ctx.Response.Body = client;
                turn.Remember(transcript, finished && !ct.IsCancellationRequested ? tap.Reply : sent.ToString());
            }
        }

        if (!started && ctx.Response.StatusCode != StatusCodes.Status200OK)
        {
            // The chat refused the turn before it produced text: its status stands, with a body that says so.
            await WriteErrorAsync(ctx, ctx.Response.StatusCode, "chat_refused", "The chat turn was refused.");
            return;
        }
        if (!started)
        {
            ctx.Response.ContentType = "text/event-stream";
            await WriteEventAsync(client, "transcript", new VoiceTranscriptEvent(transcript), ct);
        }
        if (failure is not null)
            await WriteEventAsync(client, "error", new VoiceErrorEvent(failure), ct);
        await WriteEventAsync(client, "done", new VoiceDoneEvent(tap.Reply, sentences), ct);
    }

    private static async Task WriteEventAsync<T>(Stream client, string name, T payload, CancellationToken ct)
    {
        string json = payload switch
        {
            VoiceTranscriptEvent e => JsonSerializer.Serialize(e, OpenTailStingrayJsonContext.Default.VoiceTranscriptEvent),
            VoiceSentenceEvent e => JsonSerializer.Serialize(e, OpenTailStingrayJsonContext.Default.VoiceSentenceEvent),
            VoiceDoneEvent e => JsonSerializer.Serialize(e, OpenTailStingrayJsonContext.Default.VoiceDoneEvent),
            VoiceErrorEvent e => JsonSerializer.Serialize(e, OpenTailStingrayJsonContext.Default.VoiceErrorEvent),
            _ => throw new InvalidOperationException("Unknown voice event."),
        };
        byte[] frame = Encoding.UTF8.GetBytes($"event: {name}\ndata: {json}\n\n");
        await client.WriteAsync(frame, ct);
        await client.FlushAsync(ct);
    }

    /// <summary>True when some sample reaches a peak of 0.002 (about -54 dBFS). Quieter input counts as silence.</summary>
    internal static bool HasSound(float[] samples)
    {
        foreach (float sample in samples)
            if (MathF.Abs(sample) >= 0.002f) return true;
        return false;
    }

    /// <summary>
    /// True when the transcript holds words. Whisper writes non-speech as bracketed notes ("[BLANK_AUDIO]", "[Music]",
    /// "(silence)"); a transcript made of those alone is no speech, so no chat turn runs for it.
    /// </summary>
    internal static bool HasSpeech(string transcript) =>
        Regex.Replace(transcript, @"\[[^\]]*\]|\([^)]*\)", " ").Trim().Length > 0;

    private static async Task WriteErrorAsync(HttpContext ctx, int status, string type, string message)
    {
        ctx.Response.StatusCode = status;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse(type, message), OpenTailStingrayJsonContext.Default.ErrorResponse),
            ctx.RequestAborted);
    }
}

/// <summary>The JSON answer of <c>POST /v1/audio/chat</c>.</summary>
public sealed record AudioChatResponse(
    [property: JsonPropertyName("conversation_id")] string? ConversationId,
    [property: JsonPropertyName("transcript")] string Transcript,
    [property: JsonPropertyName("reply")] string Reply,
    [property: JsonPropertyName("audio_format")] string AudioFormat,
    [property: JsonPropertyName("audio_base64")] string AudioBase64,
    [property: JsonPropertyName("timings_seconds")] AudioChatTimings Timings);

/// <summary>The time each stage of a voice turn took, in seconds (plan 3.4).</summary>
public sealed record AudioChatTimings(
    [property: JsonPropertyName("transcribe")] double Transcribe,
    [property: JsonPropertyName("reply")] double Reply,
    [property: JsonPropertyName("speak")] double Speak);
