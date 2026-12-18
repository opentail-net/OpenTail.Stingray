using OpenTail.Stingray.Diffusion;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>Plan 7.7: the diffusion loops have no cap by default, and a scoped cap bounds their concurrency and is restored.</summary>
public sealed class DiffusionParallelTests
{
    [Fact]
    public void No_cap_is_the_default()
    {
        Assert.Equal(0, DiffusionParallel.MaxDegree);
    }

    [Fact]
    public void CapFor_sets_the_cap_and_restores_the_previous_value_on_dispose()
    {
        using (DiffusionParallel.CapFor(3))
            Assert.Equal(3, DiffusionParallel.MaxDegree);
        Assert.Equal(0, DiffusionParallel.MaxDegree);
    }

    [Fact]
    public void A_capped_loop_never_runs_more_iterations_at_once_than_the_cap_and_still_runs_in_parallel()
    {
        int running = 0;
        int peak = 0;
        using (DiffusionParallel.CapFor(2))
        {
            DiffusionParallel.For(0, 400, _ =>
            {
                int now = Interlocked.Increment(ref running);
                int seen;
                do
                {
                    seen = Volatile.Read(ref peak);
                    if (now <= seen) break;
                }
                while (Interlocked.CompareExchange(ref peak, now, seen) != seen);
                Thread.SpinWait(300_000);
                Interlocked.Decrement(ref running);
            });
        }

        Assert.True(peak <= 2, $"peak concurrency {peak} is above the cap 2");
        if (Environment.ProcessorCount > 1)
            Assert.True(peak > 1, "the capped loop ran one iteration at a time");
    }
}
