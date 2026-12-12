using System.Text;
using System.Text.Json;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;

namespace OpenTail.Stingray.Server;

/// <summary>
/// One MCP server as a server-tool source, over whatever transport the factory returns. It connects on first use,
/// drops the connection after a failed call so the next call reconnects, and closes it when disposed. Per-call time
/// limits come from the <see cref="CancellationToken"/> the caller passes.
/// </summary>
public sealed class McpToolSource : IServerToolSource, IAsyncDisposable
{
    private readonly Func<IClientTransport> _transportFactory;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private McpClient? _client;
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
        McpClient? client;
        await _gate.WaitAsync();
        try
        {
            client = _client;
            _client = null;
        }
        finally
        {
            _gate.Release();
        }
        if (client is not null) await client.DisposeAsync();
    }

    private async Task<T> WithClientAsync<T>(Func<McpClient, Task<T>> action, CancellationToken ct)
    {
        McpClient client = await ConnectAsync(ct);
        try
        {
            return await action(client);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // The connection may be broken (server exited, transport closed): drop it so the next call reconnects.
            await ForgetAsync(client);
            throw;
        }
    }

    private async Task<McpClient> ConnectAsync(CancellationToken ct)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _gate.WaitAsync(ct);
        try
        {
            if (_client is { } live) return live;
            IClientTransport transport = _transportFactory();
            try
            {
                _client = await McpClient.CreateAsync(transport, null, null, ct);
            }
            catch
            {
                if (transport is IAsyncDisposable disposable) await disposable.DisposeAsync();
                throw;
            }
            return _client;
        }
        finally
        {
            _gate.Release();
        }
    }

    private async Task ForgetAsync(McpClient broken)
    {
        await _gate.WaitAsync();
        try
        {
            if (ReferenceEquals(_client, broken)) _client = null;
        }
        finally
        {
            _gate.Release();
        }
        try
        {
            await broken.DisposeAsync();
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
