using System.Buffers.Binary;
using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine;
using static OpenTail.Stingray.Server.Endpoints.SpeechRoute;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>Incremental native LFM3 speech as 24 kHz mono signed PCM16 little-endian.</summary>
internal static class Lfm3SpeechStreamEndpoint
{
    internal static async Task HandleAsync(HttpContext ctx)
    {
        SpeechRequest? request;
        try
        {
            request = await JsonSerializer.DeserializeAsync<SpeechRequest>(ctx.Request.Body, cancellationToken: ctx.RequestAborted);
        }
        catch (JsonException)
        {
            await WriteSpeechErrorAsync(ctx, 400, "invalid_request_error", "Invalid JSON request body.");
            return;
        }
        if (request is null || string.IsNullOrWhiteSpace(request.Input) || !Lfm3NativeSpeech.IsModel(request.Model))
        {
            await WriteSpeechErrorAsync(ctx, 400, "invalid_request_error", "An LFM3 model and input text are required.");
            return;
        }
        if (request.ResponseFormat is { Length: > 0 } format && !format.Equals("pcm", StringComparison.OrdinalIgnoreCase))
        {
            await WriteSpeechErrorAsync(ctx, 400, "invalid_request_error", "The streaming response format must be 'pcm'.");
            return;
        }
        if (Lfm3NativeSpeech.Validate(request) is { } error)
        {
            await WriteSpeechErrorAsync(ctx, 400, "invalid_request_error", error);
            return;
        }

        ModelRuntimeHandle? handle = null;
        try
        {
            var service = ctx.RequestServices.GetRequiredService<IInferenceService>();
            IInferenceEngine engine;
            if (service.IsMultiModel)
            {
                handle = await service.AcquireAsync(service.ResolveModel(request.Model), ctx.RequestAborted);
                engine = handle.Runtime.Loaded.Engine;
            }
            else engine = ctx.RequestServices.GetRequiredService<IInferenceEngine>();
            if (engine is not InferenceEngine { Lfm3SpeechProjectorPath: { } path } native)
            {
                await WriteSpeechErrorAsync(ctx, 503, "model_not_installed",
                    "Native LFM3 speech requires the CPU LFM3-Omni model and its generation projector.");
                return;
            }
            _ = Lfm3SpeechPrompt.Resolve(native.SpeechTokenizer);
            string prompt = Lfm3SpeechPrompt.Render(request.Input, request.Language, request.Voice);
            await using var chunks = native.GenerateSpeechPcmAsync(prompt, Lfm3SpeechDepthformer.LanguageWidth,
                (hidden, advance, ct) => Lfm3NativeSpeech.Generate(path, hidden, advance, request.Seed, ct),
                ctx.RequestAborted).GetAsyncEnumerator(ctx.RequestAborted);
            // A model can end before producing any codec frames. Ignore empty chunks
            // and start the response only after actual PCM is available.
            bool hasSamples = false;
            while (await chunks.MoveNextAsync())
            {
                if (chunks.Current.Length == 0) continue;
                hasSamples = true;
                break;
            }
            if (!hasSamples)
            {
                await WriteSpeechErrorAsync(ctx, 422, "generation_error", "LFM3 produced no speech.");
                return;
            }
            ctx.Response.ContentType = "audio/pcm; rate=24000; channels=1";
            long samplesWritten = 0;
            while (hasSamples)
            {
                byte[] pcm = EncodePcm16(chunks.Current);
                await ctx.Response.Body.WriteAsync(pcm, ctx.RequestAborted);
                samplesWritten += chunks.Current.Length;
                ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = samplesWritten / 24000.0;
                await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
                hasSamples = await chunks.MoveNextAsync();
            }
        }
        catch (ModelNotFoundException ex) when (!ctx.Response.HasStarted)
        {
            await WriteSpeechErrorAsync(ctx, 404, "invalid_request_error", ex.Message);
        }
        catch (ContextLimitExceededException ex) when (!ctx.Response.HasStarted)
        {
            await WriteSpeechErrorAsync(ctx, ContextLimitRefusal.StatusCode, ContextLimitRefusal.ErrorType,
                ContextLimitRefusal.Message(ex));
        }
        catch (Exception ex) when (!ctx.Response.HasStarted && ex is InsufficientResourcesException or NotSupportedException)
        {
            await WriteSpeechErrorAsync(ctx, 503, "model_unavailable", ex.Message);
        }
        finally { handle?.Dispose(); }
    }

    internal static byte[] EncodePcm16(ReadOnlySpan<float> samples)
    {
        byte[] bytes = new byte[checked(samples.Length * 2)];
        for (int i = 0; i < samples.Length; i++)
        {
            float sample = samples[i];
            if (!float.IsFinite(sample)) throw new InvalidDataException("Speech contains a non-finite sample.");
            sample = Math.Clamp(sample, -1f, 1f);
            short value = (short)MathF.Round(sample * (sample < 0 ? 32768f : 32767f));
            BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i * 2, 2), value);
        }
        return bytes;
    }
}
