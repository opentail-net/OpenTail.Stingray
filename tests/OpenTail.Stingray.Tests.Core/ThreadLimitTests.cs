using OpenTail.Stingray.Cpu;
using OpenTail.Stingray.Engine.Planning;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>The thread limit holds for every loop, and a plan without a number of its own leaves it as it is. No other test may run beside it: the limit is the process's.</summary>
[Collection(nameof(ThreadLimitTests))]
[CollectionDefinition(nameof(ThreadLimitTests), DisableParallelization = true)]
public sealed class ThreadLimitTests : IDisposable
{
    private readonly int _before = SimdKernels.CpuThreads;

    public void Dispose() => SimdKernels.CpuThreads = _before;

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void TheLimit_HoldsForPlainLoops(int limit)
    {
        SimdKernels.CpuThreads = limit;
        int now = 0, most = 0;
        LimitedParallel.For(0, 64, _ =>
        {
            int running = Interlocked.Increment(ref now);
            for (int seen; (seen = Volatile.Read(ref most)) < running && Interlocked.CompareExchange(ref most, running, seen) != seen;) { }
            Thread.Sleep(5);
            Interlocked.Decrement(ref now);
        });
        Assert.InRange(most, 1, limit);
    }

    /// <summary>From October to December 2026 such a plan carried the number of logical processors, which overwrote STINGRAY_CPU_THREADS at each load.</summary>
    [Fact]
    public void APlanWithoutANumber_KeepsTheOneInForce()
    {
        SimdKernels.CpuThreads = 3;
        Assert.Equal(3, BackendCapabilities.Detect(noGpuProbe: true).RecommendedThreadCount);
    }

    [Fact]
    public void TheDefault_IsEveryLogicalProcessor()
    {
        Assert.SkipUnless(string.IsNullOrEmpty(Environment.GetEnvironmentVariable("STINGRAY_CPU_THREADS")), "STINGRAY_CPU_THREADS is set");
        Assert.Equal(Environment.ProcessorCount, _before);
    }
}
