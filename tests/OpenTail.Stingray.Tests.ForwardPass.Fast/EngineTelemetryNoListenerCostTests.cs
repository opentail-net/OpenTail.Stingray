using System.Diagnostics;
using OpenTail.Stingray.Engine;
using Xunit;

namespace OpenTail.Stingray.Tests.ForwardPass.Fast;

/// <summary>
/// Cost of the engine's telemetry calls with no listener attached (OpenTelemetry plan, acceptance A12a). These are the calls the
/// decode path makes: one iteration check per batched decode step, and a few per-request calls. Each must take its disabled branch
/// and must not allocate. The time per call is printed so the overhead can be set against one decode step.
/// The class is in the EngineTelemetry collection, which runs without parallelisation, so no listener from another test is attached.
/// </summary>
[Collection("EngineTelemetry")]
public sealed class EngineTelemetryNoListenerCostTests
{
    private const int Calls = 5_000_000;
    private readonly ITestOutputHelper _output;

    public EngineTelemetryNoListenerCostTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void IterationCheck_WithNoListener_TakesTheDisabledBranch_AndDoesNotAllocate()
    {
        Assert.False(EngineTelemetry.IterationEnabled, "a listener is attached, so this is not the disabled path");

        int hits = 0;
        for (int i = 0; i < 1000; i++) if (EngineTelemetry.IterationEnabled) hits++;

        long bytes0 = GC.GetAllocatedBytesForCurrentThread();
        long t0 = Stopwatch.GetTimestamp();
        for (int i = 0; i < Calls; i++) if (EngineTelemetry.IterationEnabled) hits++;
        long t1 = Stopwatch.GetTimestamp();
        long bytes1 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0, hits);
        Assert.Equal(0, bytes1 - bytes0);
        Report("batch iteration check (IterationEnabled)", t0, t1);
    }

    [Fact]
    public void RequestCalls_WithNoListener_TakeTheDisabledBranch_AndDoNotAllocate()
    {
        Assert.False(EngineTelemetry.Source.HasListeners(), "a listener is attached, so this is not the disabled path");

        int activities = 0, enabled = 0;
        for (int i = 0; i < 1000; i++)
        {
            if (EngineTelemetry.TryStartActivity("opentail.engine.generate", ActivityKind.Internal, default) is not null) activities++;
            if (EngineTelemetry.Enabled) enabled++;
        }

        long bytes0 = GC.GetAllocatedBytesForCurrentThread();
        long t0 = Stopwatch.GetTimestamp();
        for (int i = 0; i < Calls; i++)
        {
            if (EngineTelemetry.TryStartActivity("opentail.engine.generate", ActivityKind.Internal, default) is not null) activities++;
            if (EngineTelemetry.Enabled) enabled++;
        }
        long t1 = Stopwatch.GetTimestamp();
        long bytes1 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0, activities);
        Assert.Equal(0, enabled);
        Assert.Equal(0, bytes1 - bytes0);
        Report("request calls (TryStartActivity + Enabled)", t0, t1);
    }

    private void Report(string what, long t0, long t1)
    {
        double nsPerCall = (t1 - t0) * 1e9 / Stopwatch.Frequency / Calls;
        string line = $"[EngineTelemetryNoListener] {what}: {nsPerCall:F2} ns per call over {Calls:N0} calls, 0 bytes allocated";
        _output.WriteLine(line);
        Console.WriteLine(line);
    }
}
