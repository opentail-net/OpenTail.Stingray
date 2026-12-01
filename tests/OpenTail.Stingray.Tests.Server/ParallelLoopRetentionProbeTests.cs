using OpenTail.Stingray.Cpu;
using Xunit;

namespace OpenTail.Stingray.Tests.Server;

/// <summary>
/// Opt-in probe (STINGRAY_RUN_MEMORY_PROBE=1): does a parallel loop keep managed memory? Generation allocates about 8 MiB of
/// parallel-loop machinery per request (TaskReplicator and RangeWorker objects, see the stage probe's type totals). Each cycle runs
/// 1,000 parallel loops, either Parallel.For directly or the engine's SimdKernels.ParallelForUncapped, and reads managed memory
/// after a compacting collection.
/// </summary>
public sealed class ParallelLoopRetentionProbeTests
{
    private static long Collected()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        return GC.GetTotalMemory(forceFullCollection: true);
    }

    private static void Run(bool engineHelper, string label)
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }
        var sink = new int[64];
        long baseline = Collected();
        Console.WriteLine($"[ParallelProbe] {label} baseline managed {baseline / 1048576.0:F1} MiB");
        for (int cycle = 1; cycle <= 6; cycle++)
        {
            for (int call = 0; call < 1000; call++)
            {
                if (engineHelper)
                    SimdKernels.ParallelForUncapped(0, 16, i => sink[i] += call);
                else
                    Parallel.For(0, 16, i => sink[i] += call);
            }
            long managed = Collected();
            Console.WriteLine($"[ParallelProbe] {label} cycle {cycle}: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1})");
        }
        GC.KeepAlive(sink);
    }

    [Fact]
    public void ParallelFor_1000PerCycle_RetainsNothing()
    {
        Run(engineHelper: false, label: "Parallel.For");
    }

    [Fact]
    public void EngineParallelForUncapped_1000PerCycle_RetainsNothing()
    {
        Run(engineHelper: true, label: "ParallelForUncapped");
    }
}
