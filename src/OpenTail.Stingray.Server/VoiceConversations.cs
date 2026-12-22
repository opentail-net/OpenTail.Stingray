namespace OpenTail.Stingray.Server;

/// <summary>One question of a conversation and what was answered.</summary>
internal readonly record struct VoiceExchange(string Question, string Answer);

/// <summary>
/// What was said so far, per <c>conversation_id</c>, for the voice route. In memory only: nothing is written to disk, and a conversation is forgotten
/// after <see cref="KeepFor"/> without a question, when <see cref="MaxConversations"/> newer ones exist, or when the server stops.
/// </summary>
internal sealed class VoiceConversations(TimeProvider? clock = null)
{
    internal const int MaxConversations = 64, MaxIdLength = 128;

    /// <summary>The most text kept per conversation. Past it the oldest half goes at once, so the start of the prompt, which the prefix cache
    /// matches on, changes rarely instead of at every turn.</summary>
    internal const int MaxCharacters = 16_000;

    internal static readonly TimeSpan KeepFor = TimeSpan.FromMinutes(30);

    private readonly TimeProvider _clock = clock ?? TimeProvider.System;
    private readonly Dictionary<string, Conversation> _all = new(StringComparer.Ordinal);

    private sealed class Conversation
    {
        public readonly SemaphoreSlim OneAtATime = new(1, 1);
        public readonly List<VoiceExchange> Said = [];
        public int Users;
        public DateTimeOffset LastUsed;
    }

    /// <summary>The turn being answered. Turns of one conversation run one after the other, so a question asked over an answer sees what was said.</summary>
    internal sealed class Turn : IDisposable
    {
        private readonly VoiceConversations? _owner;
        private readonly Conversation? _conversation;

        internal static readonly Turn Alone = new(null, null);

        private Turn(VoiceConversations? owner, Conversation? conversation) => (_owner, _conversation) = (owner, conversation);

        internal static Turn Of(VoiceConversations owner, object conversation) => new(owner, (Conversation)conversation);

        /// <summary>What was said before this turn; empty without a conversation id.</summary>
        public IReadOnlyList<VoiceExchange> Before => _conversation?.Said ?? [];

        /// <summary>Remembers the turn. An answer cut short is remembered as far as it was sent; one that never started is not.</summary>
        public void Remember(string question, string answer)
        {
            if (_conversation is null || string.IsNullOrWhiteSpace(answer)) return;
            var said = _conversation.Said;
            said.Add(new VoiceExchange(question, answer.Trim()));
            Trim(said);
        }

        public void Dispose()
        {
            if (_conversation is not null) _owner!.End(_conversation);
        }
    }

    /// <summary>Drops the oldest half once there is more than <see cref="MaxCharacters"/>; the latest exchange always stays.</summary>
    internal static void Trim(List<VoiceExchange> said) => Trim(said, e => e);

    internal static void Trim<T>(List<T> said, Func<T, VoiceExchange> exchange)
    {
        int Size(T item) => exchange(item).Question.Length + exchange(item).Answer.Length;
        int total = said.Sum(Size);
        if (total <= MaxCharacters) return;
        int drop = 0;
        while (drop < said.Count - 1 && total > MaxCharacters / 2) total -= Size(said[drop++]);
        said.RemoveRange(0, drop);
    }

    /// <summary>Starts a turn, after any turn of the same conversation still running. <paramref name="caller"/> keeps callers with different keys apart.</summary>
    public async Task<Turn> BeginAsync(string? caller, string? id, CancellationToken ct)
    {
        if (string.IsNullOrEmpty(id)) return Turn.Alone;
        string key = caller + "\n" + id;
        Conversation conversation;
        lock (_all)
        {
            var now = _clock.GetUtcNow();
            foreach (var (old, c) in _all.Where(p => p.Value.Users == 0 && now - p.Value.LastUsed > KeepFor).ToList()) _all.Remove(old);
            if (!_all.TryGetValue(key, out conversation!))
            {
                if (_all.Count >= MaxConversations && _all.Where(p => p.Value.Users == 0).OrderBy(p => p.Value.LastUsed).Select(p => p.Key).FirstOrDefault() is { } oldest)
                    _all.Remove(oldest);
                _all[key] = conversation = new Conversation();
            }
            conversation.Users++;
        }
        try { await conversation.OneAtATime.WaitAsync(ct); }
        catch
        {
            lock (_all) Leave(conversation);
            throw;
        }
        return Turn.Of(this, conversation);
    }

    private void End(Conversation conversation)
    {
        conversation.OneAtATime.Release();
        lock (_all) Leave(conversation);
    }

    private void Leave(Conversation conversation)
    {
        conversation.Users--;
        conversation.LastUsed = _clock.GetUtcNow();
    }
}
