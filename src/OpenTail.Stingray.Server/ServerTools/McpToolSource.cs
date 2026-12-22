using System.Text;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;

namespace OpenTail.Stingray.Server;

/// <summary>
/// One MCP server as a server-tool source, over whatever transport the factory returns. It connects on first use,
/// drops the connection after a call fails on it so the next call reconnects, and closes it when disposed. Calls share the
/// connection: a call the server merely refuses does not drop it, and a dropped one is closed only when its other calls have
/// ended. Per-call time limits come from the <see cref="CancellationToken"/> the caller passes.
/// </summary>
public sealed class McpToolSource : IServerToolSource, IAsyncDisposable
{
    private readonly Func<IClientTransport> _transportFactory;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private Connection? _connection;
    private bool _disposed;

    public McpToolSource(string name, Func<IClientTransport> transportFactory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(transportFactory);
        Name = name;
        _transportFactory = transportFactory;
    }

    public string Name { get; }

    public async Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct)
    {
        return await WithClientAsync(async client =>
        {
            var tools = await client.ListToolsAsync(cancellationToken: ct);
            return (IReadOnlyList<ServerToolDefinition>)[.. tools.Select(t => new ServerToolDefinition(t.Name, t.Description, t.JsonSchema))];
        }, ct);
    }

    public async Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct)
    {
        var args = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (arguments.ValueKind == JsonValueKind.Object)
            foreach (var property in arguments.EnumerateObject())
                args[property.Name] = ToClr(property.Value);

        return await WithClientAsync(async client =>
        {
            CallToolResult result = await client.CallToolAsync(tool, args, cancellationToken: ct);
            return Render(result);
        }, ct);
    }

    /// <summary>
    /// The text the model reads for an MCP result: text blocks joined by newlines, a short note for each non-text block,
    /// and an <c>Error:</c> prefix when the server flagged the result as an error.
    /// </summary>
    internal static string Render(CallToolResult result)
    {
        var sb = new StringBuilder();
        foreach (ContentBlock block in result.Content ?? [])
        {
            if (sb.Length > 0) sb.Append('\n');
            if (block is TextContentBlock text) sb.Append(text.Text);
            else sb.Append('[').Append(block.Type).Append(" omitted]");
        }
        string body = sb.ToString();
        if (result.IsError == true)
            return "Error: " + (body.Length > 0 ? body : "the tool reported an error");
        return body;
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        _disposed = true;
        Connection? connection;
        await _gate.WaitAsync();
        try
        {
            connection = _connection;
            _connection = null;
        }
        finally
        {
            _gate.Release();
        }
        if (connection is not null) await connection.Client.DisposeAsync();
    }

    private async Task<T> WithClientAsync<T>(Func<McpClient, Task<T>> action, CancellationToken ct)
    {
        Connection connection = await ConnectAsync(ct);
        bool broken = false;
        try
        {
            return await action(connection.Client);
        }
        catch (Exception ex) when (ex is not (OperationCanceledException or McpProtocolException))
        {
            // The connection may be broken (server exited, transport closed): drop it so the next call reconnects. A protocol
            // error is an answer from a server that is still there (unknown tool, bad arguments), so it is not one of these.
            broken = true;
            throw;
        }
        finally
        {
            await ReleaseAsync(connection, broken);
        }
    }

    /// <summary>A shared connection and the calls using it. Changed only under <see cref="_gate"/>.</summary>
    private sealed class Connection(McpClient client)
    {
        public McpClient Client { get; } = client;
        public int Users { get; set; }
        public bool Dropped { get; set; }
    }

    /// <summary>The live connection, opened if there is none, with this call counted on it.</summary>
    private async Task<Connection> ConnectAsync(CancellationToken ct)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _gate.WaitAsync(ct);
        try
        {
            if (_connection is { } live)
            {
                // A session that ended while nobody was calling (the server exited) can swallow the next call, which then waits
                // out its time limit. Time limits do not drop a connection, so without this check every later call would too.
                if (!live.Client.Completion.IsCompleted)
                {
                    live.Users++;
                    return live;
                }
                live.Dropped = true;
                _connection = null;
                if (live.Users == 0)
                {
                    try { await live.Client.DisposeAsync(); }
                    catch (Exception) { /* It has already ended; closing it must not stop the new connection. */ }
                }
            }
            IClientTransport transport = _transportFactory();
            try
            {
                _connection = new Connection(await McpClient.CreateAsync(transport, null, null, ct)) { Users = 1 };
            }
            catch
            {
                if (transport is IAsyncDisposable disposable) await disposable.DisposeAsync();
                throw;
            }
            return _connection;
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>Ends one call's use. A broken connection takes no new calls, and is closed when its last call has ended.</summary>
    private async Task ReleaseAsync(Connection connection, bool broken)
    {
        bool close;
        await _gate.WaitAsync();
        try
        {
            connection.Users--;
            if (broken)
            {
                connection.Dropped = true;
                if (ReferenceEquals(_connection, connection)) _connection = null;
            }
            close = connection.Dropped && connection.Users == 0;
        }
        finally
        {
            _gate.Release();
        }
        if (!close) return;
        try
        {
            await connection.Client.DisposeAsync();
        }
        catch (Exception)
        {
            // Closing a connection that already failed must not hide the error that caused the reset.
        }
    }

    /// <summary>JSON arguments as plain CLR values, which the SDK serialises without relying on JsonElement support.</summary>
    private static object? ToClr(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.String => value.GetString(),
        JsonValueKind.Number => value.TryGetInt64(out long l) ? l : value.GetDouble(),
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        JsonValueKind.Array => value.EnumerateArray().Select(ToClr).ToList(),
        JsonValueKind.Object => value.EnumerateObject().ToDictionary(p => p.Name, p => ToClr(p.Value), StringComparer.Ordinal),
        _ => null,
    };
}

/// <summary>Reads the common MCP client config (<c>STINGRAY_MCP_CONFIG</c>) into server-tool sources.</summary>
public static class McpConfigFile
{
    /// <summary>
    /// Parses <c>{"mcpServers": {"name": {"command": "...", "args": [...], "env": {...}}}}</c> and
    /// <c>{"mcpServers": {"name": {"url": "http://..."}}}</c>. Nothing connects here: each source connects on first use.
    /// </summary>
    public static IReadOnlyList<McpToolSource> Load(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path), new JsonDocumentOptions
        {
            CommentHandling = JsonCommentHandling.Skip,
            AllowTrailingCommas = true,
        });
        if (doc.RootElement.ValueKind != JsonValueKind.Object
            || !doc.RootElement.TryGetProperty("mcpServers", out JsonElement servers)
            || servers.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException($"{path}: expected a JSON object with an \"mcpServers\" object.");

        var sources = new List<McpToolSource>();
        foreach (JsonProperty entry in servers.EnumerateObject())
        {
            string name = entry.Name;
            JsonElement def = entry.Value;
            if (def.ValueKind != JsonValueKind.Object)
                throw new InvalidOperationException($"{path}: MCP server '{name}' must be a JSON object.");

            if (def.TryGetProperty("command", out JsonElement commandEl) && commandEl.ValueKind == JsonValueKind.String)
            {
                string command = commandEl.GetString() ?? throw new InvalidOperationException($"{path}: MCP server '{name}' has an empty command.");
                string[] args = def.TryGetProperty("args", out JsonElement argsEl) && argsEl.ValueKind == JsonValueKind.Array
                    ? [.. argsEl.EnumerateArray().Select(a => a.GetString() ?? "")]
                    : [];
                Dictionary<string, string?> env = new(StringComparer.Ordinal);
                if (def.TryGetProperty("env", out JsonElement envEl) && envEl.ValueKind == JsonValueKind.Object)
                    foreach (JsonProperty p in envEl.EnumerateObject())
                        env[p.Name] = p.Value.GetString();
                sources.Add(new McpToolSource(name, () => new StdioClientTransport(new StdioClientTransportOptions
                {
                    Name = name,
                    Command = command,
                    Arguments = args,
                    EnvironmentVariables = env,
                }, null)));
            }
            else if (def.TryGetProperty("url", out JsonElement urlEl) && urlEl.ValueKind == JsonValueKind.String)
            {
                var endpoint = new Uri(urlEl.GetString()!, UriKind.Absolute);
                sources.Add(new McpToolSource(name, () => new HttpClientTransport(new HttpClientTransportOptions
                {
                    Name = name,
                    Endpoint = endpoint,
                }, null)));
            }
            else
            {
                throw new InvalidOperationException($"{path}: MCP server '{name}' needs a \"command\" or a \"url\".");
            }
        }
        return sources;
    }
}
