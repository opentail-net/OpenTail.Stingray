using System.Text.Json;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>How a request whose generation failed is answered, the same on every route.</summary>
internal static class GenerationFailure
{
    /// <summary>
    /// A full engine queue is the client's cue to retry, as the concurrency gate's 429 is; anything else is an internal error
    /// that carries its message.
    /// </summary>
    internal static (int Status, string Type) Describe(Exception ex) => ex is EngineQueueFullException
        ? (StatusCodes.Status429TooManyRequests, "rate_limit_error")
        : (StatusCodes.Status500InternalServerError, "internal_error");

    /// <summary>Answers a request whose response has not started.</summary>
    internal static Task WriteAsync(HttpContext ctx, Exception ex)
    {
        (int status, string type) = Describe(ex);
        ctx.Response.StatusCode = status;
        if (status == StatusCodes.Status429TooManyRequests) ctx.Response.Headers.RetryAfter = "1";
        ctx.Response.ContentType = "application/json";
        return ctx.Response.WriteAsync(
            JsonSerializer.Serialize(new ErrorResponse(type, ex.Message), OpenTailStingrayJsonContext.Default.ErrorResponse), ctx.RequestAborted);
    }

    /// <summary>Logs a failure that reaches the client as an event, because the stream's 200 status is already sent.</summary>
    internal static void LogStreamed(HttpContext ctx, Exception ex) =>
        ctx.RequestServices.GetService<ILoggerFactory>()?
            .CreateLogger("OpenTail.Stingray.Server.Endpoints")
            .LogError(ex, "Generation failed after the streaming response was committed; the stream ends with an error event.");
}
