namespace OpenTail.Stingray.Engine.Planning;

/// <summary>
/// The automatic KV-admission and prefix-cache budgets, derived from one base (plan 7.5).
/// <para>
/// Base = total host memory − the chat model's weight file − the companion models held beside it (the image model, and the
/// default transcription model). KV = half of the base; the batching engine's admission cap was previously half of total host
/// memory, which ignored the weights and every companion. Prefix cache = the existing qwen4exp rule, min(4 GiB, 8% of total host
/// memory), raised to hold the saved caches on disk when they are larger (a saved state is loaded into the prefix cache, and a
/// cache that does not fit is refused), and capped at what remains of the base after KV, so KV and prefix never add up to more
/// than the base. The raise does not change the KV figure.
/// </para>
/// </summary>
public static class AutomaticMemoryBudget
{
    private const long Mib = 1024L * 1024L;
    private const long PrefixCapMib = 4096;

    /// <summary>The derived values and the base they came from, in bytes.</summary>
    public readonly record struct Result(long BaseBytes, long KvBytes, long PrefixBytes);

    /// <summary>
    /// Derives the two budgets. Negative inputs are rejected; a base that the weights and companions exceed is zero, not negative.
    /// <paramref name="savedCacheBytes"/> is the size of the saved caches on disk: when it is larger than the prefix rule, the prefix
    /// cap is raised to hold them (plus 1 MiB, since the budget is passed on in whole MiB), still capped at what the base leaves after KV.
    /// </summary>
    public static Result Derive(long hostTotalBytes, long chatWeightBytes, long companionReservedBytes, long savedCacheBytes = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(hostTotalBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(chatWeightBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(companionReservedBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(savedCacheBytes);

        long baseBytes = Math.Max(0, hostTotalBytes - chatWeightBytes - companionReservedBytes);
        long kvBytes = baseBytes / 2;
        long prefixRuleBytes = Math.Min(PrefixCapMib, hostTotalBytes / Mib * 8 / 100) * Mib;
        long savedRoomBytes = savedCacheBytes > 0 ? savedCacheBytes + Mib : 0;
        long prefixBytes = Math.Min(Math.Max(prefixRuleBytes, savedRoomBytes), baseBytes - kvBytes);
        return new Result(baseBytes, kvBytes, prefixBytes);
    }

    /// <summary>
    /// The batching budgets a plan carries, in MiB. An explicit KV setting wins (positive MiB, or negative for unlimited), and an
    /// explicit prefix setting wins too. Otherwise, under continuous batching, the automatic values come from <see cref="Derive"/>:
    /// KV is at least 1 MiB (zero would mean "automatic" to the engine again), and the prefix cache is derived only for qwen4exp;
    /// other architectures keep the engine's own 256 MiB default (null here). Sequential plans carry no automatic values.
    /// </summary>
    public static (long? KvBudgetMb, long? PrefixCacheMb) ResolveBatching(ExecutionRequest request, string architecture, long hostTotalBytes)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(architecture);
        long? kvMb = request.KvBudgetMb is > 0 or < 0 ? request.KvBudgetMb : null;
        long? prefixMb = request.PrefixCacheMb;
        if (request.BatchingMode != BatchingMode.Continuous || (kvMb is not null && prefixMb is not null))
            return (kvMb, prefixMb);

        var derived = Derive(hostTotalBytes, request.ChatWeightBytes, request.CompanionReservedBytes, request.SavedCacheBytes);
        kvMb ??= Math.Max(1, derived.KvBytes / Mib);
        prefixMb ??= ArchitectureRegistry.Find(architecture)?.RetainsWholeSequenceStates == true ? derived.PrefixBytes / Mib : (long?)null;
        return (kvMb, prefixMb);
    }
}
