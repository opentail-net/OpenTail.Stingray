using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Whisper;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// <c>POST /v1/audio/chat</c> (plan 3.2): one round trip for a voice client. A WAV upload is transcribed by the Whisper provider
/// (the catalog's default transcription model), the transcript is answered by the same chat path as <c>/v1/chat/completions</c>
/// (thinking off, short answers), and the answer is spoken with Kokoro's default voice. The response is JSON with the transcript,
/// the reply and the speech as base64 WAV. The clients that chain the routes themselves keep using them.
/// </summary>
internal static class AudioChatEndpoints
{
    /// <summary>Longest reply, in tokens. Short, because the reply is spoken (plan 3.2).</summary>
    internal const int ReplyMaxTokens = 256;

    /// <summary>The Kokoro voice used for the reply.</summary>
    internal const string Voice = "af_heart";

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
        var file = form.Files.GetFile("file");
        if (file is null || file.Length == 0)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error", "'file' (a WAV upload) is required.");
            return;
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
            return;
        }
        if (samples.Length == 0)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "invalid_request_error", "'file' contains no audio.");
            return;
        }

        // Silence is refused before any model runs: Whisper writes words for it (an all-zero clip comes back as "you").
        if (!HasSound(samples))
        {
            await WriteErrorAsync(ctx, StatusCodes.Status422UnprocessableEntity, "no_speech", "No speech was recognised in the file.");
            return;
        }

        string? conversationId = form["conversation_id"].FirstOrDefault();
        ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = (double)samples.Length / sampleRate;

        // 1. Transcribe with the catalog's default model. A model that is not installed is a 503 that says so.
        var voices = ctx.RequestServices.GetRequiredService<IVoiceEngines>();
        string transcript;
        var stage = Stopwatch.StartNew();
        try
        {
            transcript = voices.Transcribe(samples, sampleRate);
        }
        catch (TranscriptionModelUnavailableException ex)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status503ServiceUnavailable, "model_not_installed", ex.Message);
            return;
        }
        if (!HasSpeech(transcript))
        {
            await WriteErrorAsync(ctx, StatusCodes.Status422UnprocessableEntity, "no_speech", "No speech was recognised in the file.");
            return;
        }

        // 2. Answer through the chat path. ExecuteChatAsync writes its response to ctx.Response, so the body is captured here and
        // read back. That keeps one chat path (templates, thinking flags, collections, tools) for both routes.
        var chatRequest = new ChatCompletionRequest(
            Model: null,
            Messages: [new OaiMessage(Role: "user", Content: JsonSerializer.SerializeToElement(transcript))],
            MaxTokens: ReplyMaxTokens,
            Temperature: 0f,
            TopP: null,
            Stream: false,
            LogitBias: null,
            ResponseFormat: null,
            EnableThinking: false);

        double transcribeSeconds = stage.Elapsed.TotalSeconds;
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
            clip = voices.Speak(reply, Voice);
        }
        catch (SpeechModelUnavailableException ex)
        {
            await WriteErrorAsync(ctx, StatusCodes.Status503ServiceUnavailable, "model_not_installed", ex.Message);
            return;
        }
        ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = clip.Seconds;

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
