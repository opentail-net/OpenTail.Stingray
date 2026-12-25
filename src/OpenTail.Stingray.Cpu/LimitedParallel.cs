namespace OpenTail.Stingray.Cpu;

/// <summary>
/// <see cref="System.Threading.Tasks.Parallel"/> with at most <see cref="SimdKernels.CpuThreads"/> threads. The projects that compute on the processor name this class
/// <c>Parallel</c> in their GlobalUsings.cs, so no loop can forget the limit. Loops that wait for the disk name the original class in full.
/// </summary>
public static class LimitedParallel
{
    /// <summary>On the pool inside <see cref="SimdKernels.ForWriting"/>.</summary>
    public static void For(int fromInclusive, int toExclusive, Action<int> body)
    {
        if (SimdKernels.LoopsOnPool) SimdKernels.KernelFor(fromInclusive, toExclusive, body);
        else System.Threading.Tasks.Parallel.For(fromInclusive, toExclusive, SimdKernels.ParallelOpts, body);
    }

    public static void For(long fromInclusive, long toExclusive, Action<long> body) =>
        System.Threading.Tasks.Parallel.For(fromInclusive, toExclusive, SimdKernels.ParallelOpts, body);

    /// <summary>With the caller's own options, which are taken as they are.</summary>
    public static void For(int fromInclusive, int toExclusive, ParallelOptions options, Action<int> body) =>
        System.Threading.Tasks.Parallel.For(fromInclusive, toExclusive, options, body);

    public static void For<TLocal>(int fromInclusive, int toExclusive, Func<TLocal> localInit, Func<int, ParallelLoopState, TLocal, TLocal> body, Action<TLocal> localFinally) =>
        System.Threading.Tasks.Parallel.For(fromInclusive, toExclusive, SimdKernels.ParallelOpts, localInit, body, localFinally);

    /// <summary>With the caller's own options, which are taken as they are.</summary>
    public static void For<TLocal>(int fromInclusive, int toExclusive, ParallelOptions options, Func<TLocal> localInit, Func<int, ParallelLoopState, TLocal, TLocal> body,
        Action<TLocal> localFinally) =>
        System.Threading.Tasks.Parallel.For(fromInclusive, toExclusive, options, localInit, body, localFinally);

    public static void ForEach<T>(IEnumerable<T> source, Action<T> body) => System.Threading.Tasks.Parallel.ForEach(source, SimdKernels.ParallelOpts, body);

    /// <summary>With the caller's own options, which are taken as they are.</summary>
    public static void ForEach<T>(IEnumerable<T> source, ParallelOptions options, Action<T> body) => System.Threading.Tasks.Parallel.ForEach(source, options, body);

    public static void Invoke(params Action[] actions) => System.Threading.Tasks.Parallel.Invoke(SimdKernels.ParallelOpts, actions);
}
