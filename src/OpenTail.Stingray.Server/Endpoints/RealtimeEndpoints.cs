using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using OpenTail.Stingray.Server.Voice;

namespace OpenTail.Stingray.Server.Endpoints;

/// <summary><c>GET /v1/realtime</c>, a live voice conversation over a WebSocket, and <c>GET /voice</c>, a page to try it from a browser.</summary>
internal static class RealtimeEndpoints
{
    internal static void Map(IEndpointRouteBuilder app)
    {
        // A host that is not a WebApplication has to call UseWebSockets itself.
        (app as IApplicationBuilder)?.UseWebSockets(new WebSocketOptions { KeepAliveInterval = TimeSpan.FromSeconds(30), KeepAliveTimeout = TimeSpan.FromSeconds(30) });
        app.MapGet("/v1/realtime", (RequestDelegate)HandleAsync);
        app.MapGet("/voice", (RequestDelegate)(async ctx =>
        {
            ctx.Response.ContentType = "text/html; charset=utf-8";
            await using var page = typeof(RealtimeEndpoints).Assembly.GetManifestResourceStream("OpenTail.Stingray.Server.Voice.voice.html")!;
            await page.CopyToAsync(ctx.Response.Body, ctx.RequestAborted);
        }));
    }

    private static async Task HandleAsync(HttpContext ctx)
    {
        if (!ctx.WebSockets.IsWebSocketRequest)
        {
            ctx.Response.StatusCode = StatusCodes.Status426UpgradeRequired;
            await ctx.Response.WriteAsync("Open this address as a WebSocket.", ctx.RequestAborted);
            return;
        }
        if (!FromThisServer(ctx.Request))
        {
            ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
            return;
        }
        bool offered = ctx.WebSockets.WebSocketRequestedProtocols.Contains("realtime"); // what browser clients of the OpenAI API offer
        var detectors = ctx.RequestServices.GetRequiredService<VoiceDetectors>();
        using var socket = await ctx.WebSockets.AcceptWebSocketAsync(offered ? "realtime" : null);
        await new RealtimeVoiceSession(socket, ctx.RequestServices, detectors.Open(), detectors.OpenTurnEnd(), ctx.RequestAborted).RunAsync();
        if (socket.State == System.Net.WebSockets.WebSocketState.CloseReceived)
            await socket.CloseOutputAsync(System.Net.WebSockets.WebSocketCloseStatus.NormalClosure, null, CancellationToken.None);
    }

    /// <summary>
    /// Browsers let any website open a WebSocket to a server on this machine; the Origin header is the only sign of it. Pages from elsewhere are refused.
    /// Programs send no Origin and are let in like on every other route.
    /// </summary>
    internal static bool FromThisServer(HttpRequest request)
    {
        string origin = request.Headers.Origin.ToString();
        return origin.Length == 0 || (Uri.TryCreate(origin, UriKind.Absolute, out var from) && from.Authority.Equals(request.Host.Value, StringComparison.OrdinalIgnoreCase));
    }
}
