namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// The parallel loops of the diffusion models (plan 7.7). Same behaviour as <see cref="Parallel"/> with no cap, which is the
/// default. The server sets <see cref="MaxDegree"/> while it makes an image, so the image's loops leave cores for chat. The cap
/// limits the loops' own concurrency; it does not change the thread pool's limits, so chat's decode thread is not starved.
/// </summary>
public static class DiffusionParallel
{
    private static int _maxDegree;

    /// <summary>Most loop iterations run at once; 0 or less means only the general limit, <see cref="SimdKernels.CpuThreads"/> (the default).</summary>
    public static int MaxDegree
    {
        get => Volatile.Read(ref _maxDegree);
        set => Volatile.Write(ref _maxDegree, value);
    }

    /// <summary>The loop with the degree cap applied.</summary>
    public static void For(int fromInclusive, int toExclusive, Action<int> body) =>
        Parallel.For(fromInclusive, toExclusive, Options(), body);

    /// <summary>The enumeration with the degree cap applied.</summary>
    public static void ForEach<T>(IEnumerable<T> source, Action<T> body) =>
        Parallel.ForEach(source, Options(), body);

    /// <summary>Sets <see cref="MaxDegree"/> until the returned scope is disposed, then restores the value it replaced.</summary>
    public static IDisposable CapFor(int maxDegree) => new DegreeScope(maxDegree);

    /// <summary>The cap as options, for loops outside this project.</summary>
    internal static ParallelOptions Options()
    {
        int cap = MaxDegree, limit = SimdKernels.CpuThreads;
        return new ParallelOptions { MaxDegreeOfParallelism = cap > 0 ? Math.Min(cap, limit) : limit };
    }

    private sealed class DegreeScope : IDisposable
    {
        private readonly int _previous;
        private bool _disposed;

        public DegreeScope(int maxDegree)
        {
            _previous = MaxDegree;
            MaxDegree = maxDegree;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            MaxDegree = _previous;
        }
    }
}
