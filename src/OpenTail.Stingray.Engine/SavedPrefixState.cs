namespace OpenTail.Stingray.Engine;

/// <summary>
/// A retained sequence state with the tokens it stands after: what <see cref="ISavedPrefixStateHost.ExportPrefixStateAsync"/>
/// returns and <see cref="ISavedPrefixStateHost.ImportPrefixStateAsync"/> takes. The state bytes are the model's own
/// export format (for qwen4exp, <c>Qwen4ExpSequenceState.ExportTo</c>), held as a body that streams, so a state past
/// one array's size can be saved and loaded.
/// </summary>
public sealed record SavedPrefixState(int[] Tokens, SavedStateBody State);

/// <summary>
/// An engine that can save and load retained prefix states (saved document caches, features plan 2026-12-12 item 2).
/// Implemented by <see cref="ContinuousBatchingEngine"/>; the server reaches it through this interface so tests can fake it.
/// </summary>
public interface ISavedPrefixStateHost
{
    /// <summary>True when this engine can save and load states (an exact-state model with a prefix cache, batching mode).</summary>
    bool SupportsSavedPrefixStates { get; }

    /// <summary>
    /// The retained state whose tokens are exactly <paramref name="prefixText"/>'s, or null when none is held. A request
    /// whose prompt starts with the text and whose canonical history prefix is the text leaves such a state behind.
    /// </summary>
    Task<SavedPrefixState?> ExportPrefixStateAsync(string prefixText, CancellationToken ct = default);

    /// <summary>
    /// Loads a saved state as a pinned retained entry (never evicted); any prompt starting with its tokens resumes from it.
    /// True when added, false when an entry with these tokens was already held (it is pinned then). Throws
    /// <see cref="InvalidOperationException"/> when the pinned states would exceed the prefix-cache budget or the state
    /// disagrees with its tokens, <see cref="NotSupportedException"/> when <see cref="SupportsSavedPrefixStates"/> is false.
    /// </summary>
    Task<bool> ImportPrefixStateAsync(SavedPrefixState state, CancellationToken ct = default);

    /// <summary>Drops the retained entry with exactly these tokens; false when none is held.</summary>
    Task<bool> ReleasePrefixStateAsync(IReadOnlyList<int> tokens, CancellationToken ct = default);
}
