namespace OpenTail.Stingray.Server;

/// <summary>
/// Bytes held by companion models that load beside the chat model in this process (the image model, and the default
/// transcription model the voice route keeps resident), so the automatic memory budgets can subtract them (plan 7.5). Register on load and release
/// on unload. Thread-safe. The figures are estimates (checkpoint file sizes), not measured allocations.
/// </summary>
public sealed class HostMemoryLedger
{
    private readonly object _gate = new();
    private readonly Dictionary<string, long> _entries = new(StringComparer.Ordinal);

    /// <summary>Records (or replaces) the bytes held by <paramref name="name"/>.</summary>
    public void Register(string name, long bytes)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        lock (_gate) _entries[name] = bytes;
    }

    /// <summary>Forgets <paramref name="name"/>; a name that was never registered is ignored.</summary>
    public void Release(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        lock (_gate) _entries.Remove(name);
    }

    /// <summary>The sum of every registered companion's bytes.</summary>
    public long ReservedBytes
    {
        get
        {
            lock (_gate)
            {
                long sum = 0;
                foreach (long bytes in _entries.Values) sum += bytes;
                return sum;
            }
        }
    }

    /// <summary>The registered names and their bytes, for the status report.</summary>
    public IReadOnlyDictionary<string, long> Snapshot()
    {
        lock (_gate) return new Dictionary<string, long>(_entries, StringComparer.Ordinal);
    }
}
