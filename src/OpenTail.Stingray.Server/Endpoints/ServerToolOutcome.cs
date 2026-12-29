namespace OpenTail.Stingray.Server.Endpoints;

/// <summary>
/// What the server tool loop decided for a request, before any protocol writes it (features plan 1.3). The OpenAI route and the
/// Anthropic route each write the outcome in their own shape; the loop itself is the same for both.
/// </summary>
internal abstract record ServerToolOutcome
{
    /// <summary>The request selects no server tool: the route handles it as it always has.</summary>
    internal sealed record NotSelected : ServerToolOutcome;

    /// <summary>A refusal or a failure: the status and the JSON body (an OpenAI-shaped error, or the turn's own body).</summary>
    internal sealed record Refused(int Status, byte[] Body) : ServerToolOutcome;

    /// <summary>
    /// The final turn's answer, with the tool trace, the usage of every turn and the pictures the tools made. The OpenAI route
    /// writes it as before; the Anthropic route writes it as text, tool_use and image blocks.
    /// </summary>
    internal sealed record Answer(
        ChatCompletionResponse Last,
        List<ServerToolTraceEntry> Trace,
        ChatUsage Usage,
        IReadOnlyList<byte[]> Pictures,
        IReadOnlyList<byte[]>? Audio = null,
        IReadOnlyList<byte[]>? Video = null) : ServerToolOutcome;
}
