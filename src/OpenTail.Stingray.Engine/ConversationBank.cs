namespace OpenTail.Stingray.Engine;

/// <summary>A saved position of one conversation, restorable into the forward pass that made it.</summary>
public interface ISavedConversation : IDisposable
{
    /// <summary>Tokens the saved state has consumed.</summary>
    int Length { get; }

    /// <summary>Memory charged for it: an upper bound, since saved positions of one conversation share most of their rows.</summary>
    long Bytes { get; }
}

/// <summary>Reports how many contiguous positions the draft head has actually cached.</summary>
public interface IMtpCachePosition
{
    /// <summary>Number of cached head positions beginning at zero.</summary>
    int MtpCacheLength { get; }
}

/// <summary>
/// A forward pass whose state can only be returned to at saved positions (recurrent state cannot be rolled back), and that can
/// hold any number of them, from different conversations.
/// </summary>
public interface IConversationStateHost : IMtpCachePosition
{
    /// <summary>Saves the state as it stands, with what the MTP head needs to go on from it.</summary>
    ISavedConversation SaveConversation();

    /// <summary>
    /// Replaces the state by a saved one, which stays usable. Any snapshot of the pass itself (<see cref="IForwardPass.CaptureSnapshot"/>)
    /// is dropped: it belonged to the conversation that was replaced.
    /// </summary>
    void RestoreConversation(ISavedConversation saved);

}

/// <summary>
/// Saved conversation positions of a single-request engine, keyed by exactly the tokens they hold, least recently used first out.
/// Lets several conversations take turns without re-reading their history, and new ones start after a system prompt seen before.
/// Not thread-safe: the engine's request lock guards it.
/// </summary>
internal sealed class ConversationBank(long budgetBytes) : IDisposable
{
    /// <summary>A shared start shorter than this is cheaper to read again than to keep.</summary>
    public const int MinSharedTokens = 128;

    private sealed record Entry(int[] Tokens, ISavedConversation State, bool Shared);

    private readonly List<Entry> _entries = [];   // most recently used first

    public long BudgetBytes { get; } = budgetBytes;
    public long UsedBytes { get; private set; }
    public int Count => _entries.Count;

    /// <summary>The longest saved position that is a strict prefix of <paramref name="tokens"/>, now the most recently used; null when none is.</summary>
    public ISavedConversation? TakeLongest(ReadOnlySpan<int> tokens, Func<ISavedConversation, bool>? eligible = null)
    {
        int best = -1;
        for (int i = 0; i < _entries.Count; i++)
        {
            int[] held = _entries[i].Tokens;
            if (held.Length < tokens.Length && (best < 0 || held.Length > _entries[best].Tokens.Length)
                && tokens[..held.Length].SequenceEqual(held) && (eligible is null || eligible(_entries[i].State)))
                best = i;
        }
        if (best < 0) return null;
        Entry hit = _entries[best];
        _entries.RemoveAt(best);
        _entries.Insert(0, hit);
        return hit.State;
    }

    /// <summary>Tokens <paramref name="tokens"/> has in common with the start of any saved conversation.</summary>
    public int LongestCommonStart(ReadOnlySpan<int> tokens)
    {
        int best = 0;
        foreach (Entry e in _entries) best = Math.Max(best, tokens.CommonPrefixLength(e.Tokens));
        return best;
    }

    public bool Holds(ReadOnlySpan<int> tokens)
    {
        foreach (Entry e in _entries)
            if (tokens.SequenceEqual(e.Tokens)) return true;
        return false;
    }

    /// <summary>
    /// Keeps <paramref name="state"/> under <paramref name="tokens"/>, which must be what it holds; takes ownership. A
    /// <paramref name="shared"/> entry is the start several conversations have in common. With <paramref name="supersede"/>, the
    /// earlier positions of the same conversation (its strict prefixes that are not shared) are dropped.
    /// </summary>
    public void Add(int[] tokens, ISavedConversation state, bool shared, bool supersede = false)
    {
        if (state.Length != tokens.Length)
        {
            state.Dispose();
            throw new ArgumentException($"The state holds {state.Length} tokens, not {tokens.Length}.", nameof(tokens));
        }
        for (int i = _entries.Count - 1; i >= 0; i--)
        {
            Entry e = _entries[i];
            bool same = e.Tokens.AsSpan().SequenceEqual(tokens);
            bool earlier = supersede && !e.Shared && e.Tokens.Length < tokens.Length && tokens.AsSpan(0, e.Tokens.Length).SequenceEqual(e.Tokens);
            if (same) shared |= e.Shared;
            if (same || earlier) RemoveAt(i);
        }
        if (state.Bytes > BudgetBytes)
        {
            state.Dispose();
            return;
        }
        _entries.Insert(0, new Entry(tokens, state, shared));
        UsedBytes += state.Bytes;
        while (UsedBytes > BudgetBytes) RemoveAt(_entries.Count - 1);
    }

    /// <summary>
    /// Where a prompt's system part ends: the first message whose role differs from the opening one's. Chat templates open every
    /// message with the same control token followed by the role, and may write several system messages in a row (Qwen4 puts its
    /// reasoning effort in one of its own). 0 when there is no such message or the part is too short to keep.
    /// </summary>
    public static int SystemPartEnd(ReadOnlySpan<int> tokens)
    {
        for (int i = 2; i + 1 < tokens.Length; i++)
            if (tokens[i] == tokens[0] && tokens[i + 1] != tokens[1])
                return i >= MinSharedTokens ? i : 0;
        return 0;
    }

    public void Clear()
    {
        while (_entries.Count > 0) RemoveAt(_entries.Count - 1);
    }

    public void Dispose() => Clear();

    private void RemoveAt(int i)
    {
        Entry e = _entries[i];
        _entries.RemoveAt(i);
        UsedBytes -= e.State.Bytes;
        e.State.Dispose();
    }
}
