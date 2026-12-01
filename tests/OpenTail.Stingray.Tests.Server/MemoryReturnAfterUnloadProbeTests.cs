using System.Diagnostics;
using System.Globalization;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Server;

/// <summary>
/// Queue 3 probe, "Memory returned to the OS after unload": on a single-slot host that switches between two real models, does
/// private memory come back after each unload? Measurement, not a gate: it writes one TSV row per sample and asserts only that
/// each generation produced tokens and that each unload left no resident runtime. Opt in with <c>STINGRAY_RUN_MEMORY_PROBE=1</c>;
/// the TSV goes to <c>STINGRAY_MEMORY_PROBE_OUT</c> (default: the system temp folder).
/// <para>Under <see cref="ModelResidencyMode.SingleSlot"/> a released handle does not evict anything: the idle runtime stays resident
/// until the other model is acquired (<see cref="ModelRuntimeManager.AcquireAsync"/> evicts it synchronously, before its own load
/// starts). So each unload is sampled inside the loader of the model that replaces it: after the old runtime has been disposed and
/// before the new model's weights are read. This is the only point where "old model gone, new model not yet loaded" is observable.</para>
/// </summary>
public sealed class MemoryReturnAfterUnloadProbeTests
{
    private const int Cycles = 4;

    // Windows psapi: trims the process working set (used only by the opt-in STINGRAY_MEMORY_PROBE_EMPTY_WS diagnostic).
    [System.Runtime.InteropServices.DllImport("psapi.dll", SetLastError = true)]
    private static extern bool EmptyWorkingSet(IntPtr hProcess);
    private const int MaxNewTokens = 8;
    private const int ContextSize = 2048;
    private const string Prompt = "The capital of France is";

    private sealed record Row(int Index, int Cycle, string Event, long PrivateBytes, long WorkingSetBytes, long ManagedBytes, int ResidentAfter);

    [Fact]
    public async Task UnloadReturnsMemory_SingleSlotTwoModels_Probe()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") == "1", "set STINGRAY_RUN_MEMORY_PROBE=1 to run this probe");
        string? pathA = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("qwen2.5-0.5b-instruct-q4_k_m.gguf");
        string? pathB = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("qwen2.5-1.5b-instruct-q4_k_m.gguf");
        Assert.SkipUnless(pathA is not null && pathB is not null, "the two probe models were not found under a models folder");

        var idA = ModelId.Canonicalize(pathA!);
        var idB = ModelId.Canonicalize(pathB!);
        var rows = new List<Row>();
        var generated = new List<int>();

        // Set by the test before an acquisition that is expected to evict; read by the loader, which runs after that eviction.
        string? pendingEvent = null;
        int pendingCycle = 0;
        ModelRuntimeManager? manager = null;

        LoadedEngine Load(ModelId id)
        {
            if (pendingEvent is { } evt)
            {
                pendingEvent = null;
                rows.Add(Sample(manager!, rows.Count, pendingCycle, evt));
                // STINGRAY_MEMORY_PROBE_SETTLE=1 adds samples 2 s and 5 s after the unload (opt-in; separates a late release from a
                // permanent one). The extra rows are named with a suffix and are not counted by the row assertion.
                if (Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_SETTLE") == "1")
                {
                    Thread.Sleep(2000);
                    rows.Add(Sample(manager!, rows.Count, pendingCycle, evt + "_settle2s"));
                    Thread.Sleep(3000);
                    rows.Add(Sample(manager!, rows.Count, pendingCycle, evt + "_settle5s"));
                    // STINGRAY_MEMORY_PROBE_EMPTY_WS=1 (opt-in) asks Windows to trim the process working set now, after the 5 s sample, and
                    // reports how much of the working-set tail goes. Pages that go back are idle resident pages; the rest is still in use.
                    if (Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_EMPTY_WS") == "1")
                    {
                        using var self = Process.GetCurrentProcess();
                        self.Refresh();
                        long wsBefore = self.WorkingSet64;
                        bool trimmed = EmptyWorkingSet(self.Handle);
                        self.Refresh();
                        Console.WriteLine($"[UnloadProbe] {evt} after 5 s: EmptyWorkingSet ok={trimmed}, working set {wsBefore / 1048576.0:F1} -> {self.WorkingSet64 / 1048576.0:F1} MiB, private {self.PrivateMemorySize64 / 1048576.0:F1} MiB");
                    }
                }
            }
            return InferenceEngineLoader.Load(OptionsFor(id.Value));
        }

        try
        {
            manager = new ModelRuntimeManager(Load, ModelResidencyMode.SingleSlot);
            rows.Add(Sample(manager, rows.Count, 0, "baseline"));

            // STINGRAY_MEMORY_PROBE_WARMUP=1 runs one A and one B acquisition before the measured cycles, with no samples, so the first measured
            // unload is not the first use of either model (opt-in attribution switch).
            if (Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_WARMUP") == "1")
            {
                await UseAsync(manager, idA, generated);
                await UseAsync(manager, idB, generated);
                generated.Clear();
            }

            for (int cycle = 1; cycle <= Cycles; cycle++)
            {
                if (cycle > 1)
                {
                    pendingEvent = "unload_B";
                    pendingCycle = cycle - 1;
                }
                await UseAsync(manager, idA, generated);

                pendingEvent = "unload_A";
                pendingCycle = cycle;
                await UseAsync(manager, idB, generated);
            }

            // Acquiring A once more evicts the last B, which is the unload_B row of cycle Cycles.
            pendingEvent = "unload_B";
            pendingCycle = Cycles;
            using (await manager.AcquireAsync(idA))
            {
            }
        }
        finally
        {
            WriteTsv(rows);
            manager?.Dispose();
        }

        if (Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_NO_GENERATE") != "1")
            Assert.All(generated, tokens => Assert.True(tokens > 0, "a generation produced no tokens"));
        foreach (var row in rows.Where(r => r.Event.StartsWith("unload_", StringComparison.Ordinal)))
        {
            Assert.True(row.ResidentAfter == 0, $"{row.Event} cycle {row.Cycle}: {row.ResidentAfter} runtime(s) still resident after the eviction");
        }
        if (Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_SETTLE") != "1")
            Assert.Equal(Cycles * 2 + 1, rows.Count);
    }

    /// <summary>Acquires <paramref name="id"/>, generates <see cref="MaxNewTokens"/> tokens greedily, then releases the handle.</summary>
    private static async Task UseAsync(ModelRuntimeManager manager, ModelId id, List<int> generated)
    {
        using var handle = await manager.AcquireAsync(id);
        // STINGRAY_MEMORY_PROBE_NO_GENERATE=1 keeps the acquisitions and evictions and skips the generation (opt-in attribution switch).
        if (Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_NO_GENERATE") == "1")
        {
            generated.Add(0);
            return;
        }
        var engine = handle.Runtime.Engine;
        var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = MaxNewTokens };
        int tokens = 0;
        await foreach (var chunk in engine.GenerateChunksAsync(Prompt, sp))
        {
            if (chunk.Kind is GenerateChunkKind.Usage or GenerateChunkKind.Stop) continue;
            tokens++;
        }
        generated.Add(tokens);
    }

    /// <summary>Forces collection, then reads the process and managed figures. Also reports how many runtimes are resident.</summary>
    private static Row Sample(ModelRuntimeManager manager, int index, int cycle, string evt)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long managed = GC.GetTotalMemory(true);
        using var process = Process.GetCurrentProcess();
        process.Refresh();
        // Thread count is printed beside each row: a settle sample that sleeps on a pool worker can make the pool add workers, and each
        // committed stack counts as private memory.
        Console.WriteLine($"[UnloadProbe] cycle {cycle} {evt}: threads {process.Threads.Count}, private {process.PrivateMemorySize64 / 1048576.0:F1} MiB");
        return new Row(index, cycle, evt, process.PrivateMemorySize64, process.WorkingSet64, managed, manager.GetStats().ResidentModels);
    }

    // STINGRAY_MEMORY_PROBE_VULKAN=1 runs the same sequence with every layer on the Vulkan device (the setting the existing
    // accelerator residency test uses). The default stays CPU, so the recorded CPU measurements are unchanged.
    private static OpenTailStingrayServerOptions OptionsFor(string modelPath) =>
        Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_VULKAN") == "1"
            ? new() { Backend = ServerBackend.Vulkan, NGpuLayers = -1, ContextSize = ContextSize, MaxBatchSize = 1, ModelPath = modelPath }
            : new() { Backend = ServerBackend.Cpu, NGpuLayers = 0, ContextSize = ContextSize, MaxBatchSize = 1, ModelPath = modelPath };

    private static void WriteTsv(List<Row> rows)
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_OUT")
            ?? Path.Combine(Path.GetTempPath(), "memory-unload-probe.tsv");
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        var lines = new List<string> { "row\tcycle\tevent\tprivate_bytes\tworking_set_bytes\tmanaged_bytes\tresident_after" };
        foreach (var r in rows)
        {
            lines.Add(string.Join('\t',
                r.Index.ToString(CultureInfo.InvariantCulture),
                r.Cycle.ToString(CultureInfo.InvariantCulture),
                r.Event,
                r.PrivateBytes.ToString(CultureInfo.InvariantCulture),
                r.WorkingSetBytes.ToString(CultureInfo.InvariantCulture),
                r.ManagedBytes.ToString(CultureInfo.InvariantCulture),
                r.ResidentAfter.ToString(CultureInfo.InvariantCulture)));
        }
        File.WriteAllLines(path, lines);
    }
}
