using System.IO.Pipelines;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// The connection an MCP source shares between calls (review 2026-12-22, R3), against a real MCP server in this process: one
/// call's failure must not end the calls beside it.
/// </summary>
public sealed class McpToolSourceConnectionTests
{
    private static readonly JsonElement NoArguments = JsonDocument.Parse("{}").RootElement;

    [Fact]
    public async Task ACallTheServerRefuses_LeavesTheSharedConnectionAndItsOtherCallsAlone()
    {
        await using var server = new PipeServer();
        await using var source = new McpToolSource("test", server.Connect);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));

        var slow = source.CallAsync("slow", NoArguments, timeout.Token);
        await server.SlowStarted.Task.WaitAsync(timeout.Token);
        await Assert.ThrowsAnyAsync<McpException>(() => source.CallAsync("refused", NoArguments, timeout.Token));
        server.FinishSlow.SetResult();

        Assert.Equal("slow done", await slow);
        Assert.Equal("quick done", await source.CallAsync("quick", NoArguments, timeout.Token));
        Assert.Equal(1, server.Connections);
    }

    [Fact]
    public async Task AfterTheConnectionBreaks_TheNextCallOpensANewOne()
    {
        await using var server = new PipeServer();
        await using var source = new McpToolSource("test", server.Connect);
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        Assert.Equal("quick done", await source.CallAsync("quick", NoArguments, timeout.Token));

        await server.BreakAsync();
        // The client sees the end of the session a moment later, so an early call may still time out; the source must recover.
        string? answer = null;
        while (answer is null)
        {
            using var call = CancellationTokenSource.CreateLinkedTokenSource(timeout.Token);
            call.CancelAfter(TimeSpan.FromSeconds(1));
            try { answer = await source.CallAsync("quick", NoArguments, call.Token); }
            catch (Exception) when (!timeout.IsCancellationRequested) { }
        }

        Assert.Equal("quick done", answer);
        Assert.Equal(2, server.Connections);
    }

    /// <summary>An MCP server on in-memory pipes; every client connection gets its own server session.</summary>
    private sealed class PipeServer : IAsyncDisposable
    {
        private readonly List<(McpServer Server, Pipe ToServer, Pipe ToClient)> _sessions = [];
        private readonly CancellationTokenSource _stop = new();

        public int Connections => _sessions.Count;
        public TaskCompletionSource SlowStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public TaskCompletionSource FinishSlow { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public IClientTransport Connect()
        {
            Pipe toServer = new(), toClient = new();
            var transport = new StreamServerTransport(toServer.Reader.AsStream(), toClient.Writer.AsStream(), "test");
            var server = McpServer.Create(transport, new McpServerOptions
            {
                ServerInfo = new Implementation { Name = "test", Version = "1" },
                Capabilities = new ServerCapabilities { Tools = new ToolsCapability() },
                Handlers = new McpServerHandlers
                {
                    ListToolsHandler = (_, _) => ValueTask.FromResult(new ListToolsResult { Tools = [] }),
                    CallToolHandler = async (request, ct) =>
                    {
                        string name = request.Params!.Name;
                        if (name == "refused") throw new McpProtocolException("no such tool", McpErrorCode.InvalidParams);
                        if (name == "slow")
                        {
                            SlowStarted.TrySetResult();
                            await FinishSlow.Task.WaitAsync(ct);
                        }
                        return new CallToolResult { Content = [new TextContentBlock { Text = name + " done" }] };
                    },
                },
            });
            _ = server.RunAsync(_stop.Token);
            _sessions.Add((server, toServer, toClient));
            return new StreamClientTransport(toServer.Writer.AsStream(), toClient.Reader.AsStream());
        }

        /// <summary>Ends the newest session, as a server that exits does.</summary>
        public async Task BreakAsync()
        {
            var (server, toServer, toClient) = _sessions[^1];
            await server.DisposeAsync();
            await toClient.Writer.CompleteAsync();
            await toServer.Reader.CompleteAsync();
        }

        public async ValueTask DisposeAsync()
        {
            await _stop.CancelAsync();
            foreach (var (server, _, _) in _sessions) await server.DisposeAsync();
            _stop.Dispose();
        }
    }
}
