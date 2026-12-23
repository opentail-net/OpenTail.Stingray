using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace OpenTail.Stingray.Server;

/// <summary>
/// A named source of tools that the server runs on a model's behalf (an MCP server, for now). Chat requests that
/// opt in (<c>stingray_tools</c>, <c>STINGRAY_SERVER_TOOLS</c>) see its tools as <c>&lt;source&gt;__&lt;tool&gt;</c>.
/// </summary>
public interface IServerToolSource
{
    /// <summary>The configured server name. Exposed tool names are built from it.</summary>
    string Name { get; }

    /// <summary>
    /// How long a call may take when that is more than <see cref="OpenTailStingrayServerOptions.ToolTimeoutSeconds"/>: that limit is for a service
    /// that may never answer, not for work this server does itself.
    /// </summary>
    TimeSpan LongestCall => TimeSpan.Zero;

    /// <summary>Lists the tools this source offers.</summary>
    Task<IReadOnlyList<ServerToolDefinition>> ListAsync(CancellationToken ct);

    /// <summary>
    /// Runs one tool and returns the text the model will read. An error the tool reports comes back as text starting
    /// with <c>Error:</c>; a transport failure or other exception is thrown and the caller turns it into a result.
    /// </summary>
    Task<string> CallAsync(string tool, JsonElement arguments, CancellationToken ct);
}

/// <summary>One tool a <see cref="IServerToolSource"/> offers. <see cref="InputSchema"/> is the tool's JSON Schema.</summary>
public sealed record ServerToolDefinition(string Name, string? Description, JsonElement InputSchema);

/// <summary>One server-side tool call, as reported in the <c>stingray_tool_trace</c> response extension.</summary>
public sealed record ServerToolTraceEntry(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("arguments")] string Arguments,
    [property: JsonPropertyName("result_chars")] int ResultChars,
    [property: JsonPropertyName("seconds")] double Seconds,
    [property: JsonPropertyName("error")] string? Error = null);

/// <summary>
/// The configured server-tool sources, looked up by server name. Built once (the <c>STINGRAY_MCP_CONFIG</c> file is read
/// the first time a request opts in). Disposing it closes every source that holds a connection.
/// </summary>
public sealed class ServerToolRegistry : IAsyncDisposable
{
    private const int MaxExposedNameLength = 64;

    private readonly IReadOnlyList<IServerToolSource> _sources;
    private readonly Dictionary<string, IServerToolSource> _byName = new(StringComparer.Ordinal);

    public ServerToolRegistry(IEnumerable<IServerToolSource> sources)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _sources = [.. sources];
        foreach (var source in _sources)
        {
            if (string.IsNullOrWhiteSpace(source.Name))
                throw new InvalidOperationException("A server-tool source has no name.");
            if (!_byName.TryAdd(source.Name, source))
                throw new InvalidOperationException(
                    $"Two MCP servers are named '{source.Name}'. Server names must be unique.");
        }
    }

    /// <summary>Configured server names, in configuration order.</summary>
    public IReadOnlyList<string> Names => [.. _sources.Select(s => s.Name)];

    /// <summary>Every configured source, in configuration order.</summary>
    public IReadOnlyList<IServerToolSource> Sources => _sources;

    public IServerToolSource? Find(string name) => _byName.GetValueOrDefault(name);

    /// <summary>
    /// The name a model sees for a server's tool: <c>&lt;server&gt;__&lt;tool&gt;</c> with every character outside
    /// [A-Za-z0-9_-] replaced by <c>_</c>, cut to 64 characters. Two tools can still sanitise to the same name;
    /// the loop detects that and refuses the request.
    /// </summary>
    public static string ExposedName(string server, string tool)
    {
        string raw = server + "__" + tool;
        var sb = new StringBuilder(Math.Min(raw.Length, MaxExposedNameLength));
        foreach (char c in raw)
        {
            if (sb.Length == MaxExposedNameLength) break;
            sb.Append(char.IsAsciiLetterOrDigit(c) || c is '_' or '-' ? c : '_');
        }
        return sb.ToString();
    }

    public async ValueTask DisposeAsync()
    {
        foreach (var source in _sources)
        {
            if (source is IAsyncDisposable asyncDisposable) await asyncDisposable.DisposeAsync();
            else if (source is IDisposable disposable) disposable.Dispose();
        }
    }
}
