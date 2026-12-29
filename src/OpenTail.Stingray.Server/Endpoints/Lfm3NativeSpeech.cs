using OpenTail.Stingray.Audio;
using OpenTail.Stingray.Audio.Lfm3;
using OpenTail.Stingray.Engine;
using static OpenTail.Stingray.Server.Endpoints.SpeechRoute;

namespace OpenTail.Stingray.Server.Endpoints;

internal static class Lfm3NativeSpeech
{
    internal static bool IsModel(string? model) =>
        string.Equals(model, "lfm3-omni", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(model, "lfm3-omni-2b", StringComparison.OrdinalIgnoreCase);

    internal static string? Validate(SpeechRequest request)
    {
        if (request.Voice is { Length: > 0 } voice &&
            !voice.Equals("female", StringComparison.OrdinalIgnoreCase) &&
            !voice.Equals("male", StringComparison.OrdinalIgnoreCase))
            return "LFM3 voice must be 'female' or 'male'.";
        if (request.Speed != 1) return "LFM3 does not support speed adjustment.";
        if (request.ReferenceAudio is not null || request.ReferenceText is not null ||
            request.Instructions is not null || request.Phonon is not null)
            return "LFM3 does not support reference audio, reference text, instructions or phonon controls.";
        if (request.Language is { } language &&
            (language.Length is 0 or > 40 || !language.Any(char.IsLetter) ||
             language.Any(c => !char.IsLetter(c) && c != ' ' && c != '-')))
            return "LFM3 language must be a language name or ISO language code.";
        if (request.Input?.Length > 4096) return "LFM3 input must be at most 4096 characters.";
        return null;
    }

    internal static async Task HandleAsync(HttpContext ctx, SpeechRequest request)
    {
        if (Validate(request) is { } error)
        {
            await WriteSpeechErrorAsync(ctx, 400, "invalid_request_error", error);
            return;
        }

        var service = ctx.RequestServices.GetRequiredService<IInferenceService>();
        ModelRuntimeHandle? handle = null;
        IInferenceEngine engine;
        try
        {
            if (service.IsMultiModel)
            {
                handle = await service.AcquireAsync(service.ResolveModel(request.Model), ctx.RequestAborted);
                engine = handle.Runtime.Loaded.Engine;
            }
            else engine = ctx.RequestServices.GetRequiredService<IInferenceEngine>();
        }
        catch (ModelNotFoundException ex)
        {
            await WriteSpeechErrorAsync(ctx, 404, "invalid_request_error", ex.Message);
            return;
        }
        catch (InsufficientResourcesException ex)
        {
            await WriteSpeechErrorAsync(ctx, 503, "server_error", ex.Message);
            return;
        }

        using var guard = handle;
        if (engine is not InferenceEngine { Lfm3SpeechProjectorPath: { } path } native)
        {
            await WriteSpeechErrorAsync(ctx, 503, "model_not_installed",
                "Native LFM3 speech requires the CPU LFM3-Omni model and its generation projector.");
            return;
        }
        var samples = new List<float>();
        try
        {
            _ = Lfm3SpeechPrompt.Resolve(native.SpeechTokenizer);
            string prompt = Lfm3SpeechPrompt.Render(request.Input!, request.Language, request.Voice);
            await foreach (float[] chunk in native.GenerateSpeechPcmAsync(prompt, Lfm3SpeechDepthformer.LanguageWidth,
                (hidden, advance, ct) => Generate(path, hidden, advance, request.Seed, ct), ctx.RequestAborted))
                samples.AddRange(chunk);
        }
        catch (NotSupportedException ex)
        {
            await WriteSpeechErrorAsync(ctx, 503, "model_not_installed", ex.Message);
            return;
        }
        catch (SpeechFrameLimitException ex)
        {
            await WriteSpeechErrorAsync(ctx, 422, "generation_limit", ex.Message);
            return;
        }
        ctx.Items[OperationMetricsFilterExtensions.AudioSecondsItem] = samples.Count / 24000.0;
        byte[] wav = WavWriter.ToWavBytes(samples.ToArray(), 24000);
        ctx.Response.ContentType = "audio/wav";
        ctx.Response.ContentLength = wav.Length;
        await ctx.Response.Body.WriteAsync(wav, ctx.RequestAborted);
    }

    internal static IEnumerable<float[]> Generate(string path, float[] hidden, Func<float[], float[]> advance,
        int? seed, CancellationToken ct)
    {
        using var depthformer = Lfm3SpeechDepthformer.Open(path);
        using var decoder = Lfm3WaveformDecoder.Open(path);
        foreach (var chunk in Lfm3SpeechGenerator.Generate(depthformer, decoder, hidden, advance, 512,
            seed is { } value ? new Random(value) : Random.Shared, ct))
        {
            if (chunk.Reason == Lfm3SpeechGenerator.StopReason.FrameLimit)
                throw new SpeechFrameLimitException();
            yield return chunk.Samples;
        }
    }

    private sealed class SpeechFrameLimitException()
        : Exception("LFM3 speech exceeded the 512-frame generation limit.");
}
