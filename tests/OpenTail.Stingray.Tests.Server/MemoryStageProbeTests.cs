using System.Diagnostics;
using System.Globalization;
using System.Linq;
using OpenTail.Stingray.Engine;

namespace OpenTail.Stingray.Tests.Server;

/// <summary>
/// Opt-in probe (STINGRAY_RUN_MEMORY_PROBE=1): managed and process memory at each stage of a CPU model's life, so the stage that
/// keeps memory after release can be named. Stages per cycle: before the load, after the load, after one generation, and after the
/// release, which mirrors <c>ModelRuntime.Dispose</c>. Managed memory is read after a compacting collection. Growth that appears at
/// <c>after_release</c> and not before it is memory the released engine's stages left behind.
/// Output: TSV at STINGRAY_MEMORY_PROBE_OUT, or the temp folder. Cycles: STINGRAY_STAGE_PROBE_CYCLES (default 6).
/// </summary>
public sealed class MemoryStageProbeTests
{
    private static readonly int MaxNewTokens =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_MAX_NEW"), out int n) ? n : 8;
    private static readonly int ContextSize =
        int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_CTX"), out int ctx) ? ctx : 2048;
    private const string Prompt = "The capital of France is";

    private sealed record Row(int Cycle, string Stage, long PrivateBytes, long WorkingSetBytes, long ManagedBytes);

    // Records the runtime's GC allocation ticks (GCAllocationTick_V4), so each stage's allocations of 1 MB or more can be named by
    // type and size. The ticks for large objects carry the object's type name and its size.
    private sealed class AllocationTickListener : System.Diagnostics.Tracing.EventListener
    {
        public static readonly AllocationTickListener Instance = new();
        public readonly System.Collections.Concurrent.ConcurrentQueue<(string Type, long Bytes)> Large = new();

        protected override void OnEventSourceCreated(System.Diagnostics.Tracing.EventSource source)
        {
            if (source.Name == "Microsoft-Windows-DotNETRuntime")
                EnableEvents(source, System.Diagnostics.Tracing.EventLevel.Verbose, (System.Diagnostics.Tracing.EventKeywords)0x1);
        }

        protected override void OnEventWritten(System.Diagnostics.Tracing.EventWrittenEventArgs e)
        {
            if (e.EventName is null || !e.EventName.StartsWith("GCAllocationTick", StringComparison.Ordinal)) return;
            if (e.PayloadNames is null || e.Payload is null) return;
            string type = "?";
            long bytes = 0;
            for (int i = 0; i < e.PayloadNames.Count; i++)
            {
                string name = e.PayloadNames[i];
                object? value = e.Payload[i];
                if (name == "TypeName") type = value?.ToString() ?? "?";
                else if (name == "AllocationAmount64" && value is not null) bytes = Convert.ToInt64(value, CultureInfo.InvariantCulture);
                else if (name == "AllocationAmount" && bytes == 0 && value is not null) bytes = Convert.ToInt64(value, CultureInfo.InvariantCulture);
            }
            if (bytes >= 1_000_000) Large.Enqueue((type, bytes));
            if (bytes > 0) Totals.AddOrUpdate(type, bytes, (_, sum) => sum + bytes);
        }

        // Bytes by type since the last drain: each tick stands for the allocation that crossed the runtime's sampling threshold.
        public readonly System.Collections.Concurrent.ConcurrentDictionary<string, long> Totals = new();
    }

    // Prints the types that allocated the most since the last drain (approximate: ticks sample the allocation stream).
    private static void DrainTotals(int cycle, string stage)
    {
        Thread.Sleep(100);
        var top = AllocationTickListener.Instance.Totals.ToArray();
        AllocationTickListener.Instance.Totals.Clear();
        long total = top.Sum(kv => kv.Value);
        Console.WriteLine($"[TypeTotals] cycle {cycle} {stage}: {total / 1048576.0:F1} MiB sampled");
        foreach (var kv in top.OrderByDescending(kv => kv.Value).Take(8))
            Console.WriteLine($"[TypeTotals] cycle {cycle} {stage}:   {kv.Value / 1048576.0:F2} MiB {kv.Key}");
    }

    // Prints the large (1 MB or more) allocations recorded since the last drain, grouped by type and size.
    private static void DrainLarge(int cycle, string stage)
    {
        Thread.Sleep(100); // let the listener's dispatch catch up with the runtime's ticks
        var counts = new Dictionary<(string, long), int>();
        while (AllocationTickListener.Instance.Large.TryDequeue(out var item))
        {
            counts.TryGetValue(item, out int n);
            counts[item] = n + 1;
        }
        foreach (var ((type, bytes), n) in counts.OrderByDescending(kv => kv.Key.Item2 * kv.Value))
            Console.WriteLine($"[AllocProbe] cycle {cycle} {stage}: {n} x {type} of {bytes:N0} bytes");
    }

    [Fact]
    public async Task LoadGenerateRelease_ManagedAndPrivateBytesPerStage_Probe()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") == "1", "set STINGRAY_RUN_MEMORY_PROBE=1 to run this probe");
        // STINGRAY_STAGE_PROBE_MODEL names another GGUF file to run the same stages on (default: the 0.5B checkpoint).
        string modelFile = Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_MODEL") ?? "qwen2.5-0.5b-instruct-q4_k_m.gguf";
        string? path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(modelFile);
        Assert.SkipUnless(path is not null, "the probe model was not found under a models folder");

        int cycles = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_CYCLES"), out int c) ? c : 6;
        // Optional pause for a heap dump: after the release sample of cycle STINGRAY_STAGE_PROBE_PAUSE_AFTER_CYCLE, the probe writes its
        // process id to <STINGRAY_STAGE_PROBE_PAUSE_FILE>.pid and waits (up to 15 minutes) for <...>.go to exist. That sample follows a
        // compacting collection, so the dump sees the managed heap as the probe measured it.
        string? pauseFile = Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_PAUSE_FILE");
        int pauseAfter = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_PAUSE_AFTER_CYCLE"), out int pa) ? pa : 0;

        _ = AllocationTickListener.Instance;
        var rows = new List<Row>();
        rows.Add(Sample(0, "start"));
        for (int cycle = 1; cycle <= cycles; cycle++)
        {
            rows.Add(Sample(cycle, "before_load"));
            await LoadGenerateReleaseAsync(path!, cycle, rows);
            if (pauseFile is not null && cycle == pauseAfter) Pause(pauseFile);
        }
        WriteTsv(rows);
    }

    private static void Pause(string file)
    {
        File.WriteAllText(file + ".pid", Environment.ProcessId.ToString(CultureInfo.InvariantCulture));
        var deadline = DateTime.UtcNow.AddMinutes(15);
        while (!File.Exists(file + ".go") && DateTime.UtcNow < deadline) Thread.Sleep(500);
    }

    // Weak references to each cycle's components, so a survivor can be named without a heap dump. Reported after every release.
    private static readonly List<(int Cycle, string Name, WeakReference Ref)> s_weak = [];

    private static void TrackComponents(OpenTail.Stingray.Server.LoadedEngine loaded, int cycle)
    {
        void Add(string name, object? o)
        {
            if (o is not null) s_weak.Add((cycle, name, new WeakReference(o)));
        }
        Add("engine", loaded.Engine);
        Add("tokenizer", loaded.Tokenizer);
        Add("instance", loaded.Instance);
        Add("model", loaded.Instance?.Model);
        Add("chat_template", loaded.ChatTemplate);
        Add("grammar", loaded.Grammar);
    }

    // Weak references to the large arrays and dictionaries reachable from a loaded component, with the field path to each. After a
    // release, the ones still alive name what is holding memory.
    private static readonly List<(int Cycle, string Path, WeakReference Ref)> s_graph = [];

    private static void TrackGraph(object root, int cycle, string rootName)
    {
        const int MinElements = 50_000;
        var visited = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var queue = new Queue<(object Obj, string Path, int Depth)>();
        queue.Enqueue((root, rootName, 0));
        int nodes = 0;
        while (queue.Count > 0 && nodes < 200_000)
        {
            var (obj, path, depth) = queue.Dequeue();
            if (!visited.Add(obj)) continue;
            nodes++;
            if (obj is Array arr)
            {
                if (arr.Length >= MinElements && obj is not string)
                    s_graph.Add((cycle, $"{path} [{obj.GetType().Name}, {arr.Length} elements]", new WeakReference(obj)));
                var elementType = arr.GetType().GetElementType()!;
                if (depth < 6 && !elementType.IsValueType && !elementType.IsPointer && arr.Length < 1_000_000 && obj is object[])
                    foreach (var item in (object[])obj)
                        if (item is not null && item is not string) queue.Enqueue((item, path + "[]", depth + 1));
                continue;
            }
            if (depth >= 6) continue;
            var type = obj.GetType();
            string name = type.FullName ?? type.Name;
            bool interesting = name.StartsWith("Microsoft.ML.Tokenizers", StringComparison.Ordinal)
                || name.StartsWith("OpenTail.", StringComparison.Ordinal)
                || name.StartsWith("System.Collections.Generic.", StringComparison.Ordinal);
            if (!interesting) continue;
            for (Type? t = type; t is not null && t != typeof(object); t = t.BaseType)
            {
                foreach (var field in t.GetFields(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public
                    | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly))
                {
                    if (field.FieldType.IsPrimitive || field.FieldType == typeof(string)) continue;
                    object? value;
                    try { value = field.GetValue(obj); } catch { continue; }
                    if (value is not null) queue.Enqueue((value, $"{path}.{field.Name}", depth + 1));
                }
            }
        }
    }

    private static readonly List<(int Cycle, string Path, WeakReference Ref)> s_strings = [];

    private static void ReportGraphSurvivors(int cycle)
    {
        foreach (var (c, path, weak) in s_graph)
        {
            if (c > cycle || !weak.IsAlive) continue;
            Console.WriteLine($"[GraphProbe] after cycle {cycle}: cycle {c} alive {path}");
        }
        // Strings: per cycle and per array path, how many of the tracked elements are still alive, and a few of them.
        foreach (var group in s_strings.Where(x => x.Cycle <= cycle).GroupBy(x => (x.Cycle, x.Path)))
        {
            int total = group.Count();
            var alive = group.Where(x => x.Ref.IsAlive).Select(x => (string?)x.Ref.Target).Where(s => s is not null).ToList();
            if (alive.Count == 0) continue;
            string sample = string.Join(" | ", alive.Take(6).Select(s => "\"" + s + "\""));
            Console.WriteLine($"[GraphProbe] after cycle {cycle}: cycle {group.Key.Cycle} {group.Key.Path} strings alive {alive.Count} of {total}: {sample}");
        }
    }

    private static void ReportSurvivors(int cycle)
    {
        for (int i = 0; i < s_weak.Count; i++)
        {
            var (c, name, weak) = s_weak[i];
            if (c > cycle) continue;
            Console.WriteLine($"[MemoryStageProbe] survivor check after cycle {cycle}: cycle {c} {name} alive={weak.IsAlive}");
        }
    }

    // Weak references to each request's enumerable and enumerator, to see whether a request's objects outlive it.
    private static readonly List<(int Cycle, string Name, WeakReference Ref)> s_generation = [];

    private static async Task<int> GenerateCountingAsync(IInferenceEngine engine, SamplingParams sp, int cycle)
    {
        var enumerable = engine.GenerateChunksAsync(Prompt, sp);
        s_generation.Add((cycle, "enumerable", new WeakReference(enumerable)));
        var enumerator = enumerable.GetAsyncEnumerator();
        s_generation.Add((cycle, "enumerator", new WeakReference(enumerator)));
        int tokens = 0;
        try
        {
            while (await enumerator.MoveNextAsync())
            {
                var chunk = enumerator.Current;
                if (chunk.Kind is GenerateChunkKind.Usage or GenerateChunkKind.Stop) continue;
                tokens++;
            }
        }
        finally
        {
            await enumerator.DisposeAsync();
        }
        return tokens;
    }

    private static void ReportGenerationSurvivors(int cycle)
    {
        foreach (var (c, name, weak) in s_generation)
            if (c <= cycle && weak.IsAlive) Console.WriteLine($"[GenerationProbe] after cycle {cycle}: cycle {c} {name} still alive");
    }

    // Kept in its own method so the loaded engine is not a live local of the probe when the release stage is sampled.
    /// <summary>
    /// Opt-in (STINGRAY_RUN_MEMORY_PROBE=1): loads and releases the model on a thread that stays alive after each load
    /// (STINGRAY_STAGE_PROBE_PLACEMENT unset), against the same sequence on the test thread (PLACEMENT=test). The server runs its loads
    /// on reused thread-pool workers. If the persistent arm grows per thread and the test-thread arm does not, a thread that loads
    /// keeps a per-thread cache, which is the mechanism the tokenizer build showed.
    /// </summary>
    [Fact]
    public void LoadAndRelease_OnPersistentThreads_Probe()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") == "1", "set STINGRAY_RUN_MEMORY_PROBE=1 to run this probe");
        string modelFile = Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_MODEL") ?? "qwen2.5-0.5b-instruct-q4_k_m.gguf";
        string? path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep(modelFile);
        Assert.SkipUnless(path is not null, "the probe model was not found under a models folder");

        bool onTestThread = Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_PLACEMENT") == "test";
        int cycles = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_CYCLES"), out int c) ? c : 6;
        string label = onTestThread ? "test_thread" : "persistent_thread";
        Sample(0, $"{label}_start");
        var keep = new List<(Thread Thread, ManualResetEventSlim Stop)>();
        try
        {
            for (int cycle = 1; cycle <= cycles; cycle++)
            {
                if (onTestThread)
                {
                    LoadAndReleaseOnce(path!);
                }
                else
                {
                    var done = new ManualResetEventSlim(false);
                    var stop = new ManualResetEventSlim(false);
                    var thread = new Thread(() =>
                    {
                        try { LoadAndReleaseOnce(path!); }
                        finally { done.Set(); }
                        stop.Wait();
                    });
                    thread.Start();
                    done.Wait();
                    keep.Add((thread, stop));
                }
                // The aggressive collection returns committed free heap (the earlier finding), so the thread effect, if any, is not hidden under it.
                GC.Collect(2, GCCollectionMode.Aggressive, blocking: true, compacting: true);
                Sample(cycle, $"{label}_after_release");
            }
        }
        finally
        {
            foreach (var (thread, stop) in keep) { stop.Set(); thread.Join(); }
        }
    }

    // Loads and releases in its own frame, so no local of the caller keeps the engine reachable when the caller samples.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void LoadAndReleaseOnce(string modelPath)
    {
        var loaded = OpenTail.Stingray.Server.InferenceEngineLoader.Load(OptionsFor(modelPath));
        Release(loaded);
    }

    private static async Task LoadGenerateReleaseAsync(string modelPath, int cycle, List<Row> rows)
    {
        var loaded = OpenTail.Stingray.Server.InferenceEngineLoader.Load(OptionsFor(modelPath));
        TrackComponents(loaded, cycle);
        if (loaded.Tokenizer is { } tokenizer) TrackGraph(tokenizer, cycle, "tokenizer");
        TrackGraph(loaded.Engine, cycle, "engine");
        DrainLarge(cycle, "load");
        DrainTotals(cycle, "load");
        rows.Add(Sample(cycle, "after_load"));

        // STINGRAY_STAGE_PROBE_NO_GENERATE=1 skips the generation stage, to separate the load's retention from generation's.
        if (Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_NO_GENERATE") != "1")
        {
            var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = MaxNewTokens };
            int tokens = await GenerateCountingAsync(loaded.Engine, sp, cycle);
            if (tokens == 0) throw new InvalidOperationException("the probe generation produced no tokens");
        }
        // The consumer's last continuation can run inline inside the engine's teardown (its finally releases a gate). Wait on the
        // thread pool so the engine's frames have unwound before anything is sampled; otherwise the probe holds the engine alive.
        await Task.Delay(200);
        DrainLarge(cycle, "generate");
        DrainTotals(cycle, "generate");
        rows.Add(Sample(cycle, "after_generate"));

        Release(loaded);
        loaded = null!;
        // STINGRAY_STAGE_PROBE_AGGRESSIVE_GC=1 (off by default) runs one aggressive compacting collection right after release, the
        // candidate unload step. Its duration is printed, and the after_release sample that follows reflects it.
        if (Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_AGGRESSIVE_GC") == "1")
        {
            var gcWatch = Stopwatch.StartNew();
            GC.Collect(2, GCCollectionMode.Aggressive, blocking: true, compacting: true);
            Console.WriteLine($"[MemoryStageProbe] cycle {cycle} aggressive compacting collection after release took {gcWatch.Elapsed.TotalMilliseconds:F2} ms");
        }
        rows.Add(Sample(cycle, "after_release"));
        if (Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_SETTLE") == "1")
        {
            // Diagnostic only (off by default). Reads private bytes with no collection in between, so any decrease is the runtime handing
            // memory back on its own, not a side effect of the probe's own collections. Then one explicit aggressive compacting collection.
            using var self = Process.GetCurrentProcess();
            for (int s = 0; s <= 6; s++)
            {
                if (s > 0) Thread.Sleep(2000);
                self.Refresh();
                Console.WriteLine($"[MemoryStageProbe] cycle {cycle} settle t={2 * s}s: private {self.PrivateMemorySize64 / 1048576.0:F1} MiB (no collection in between)");
            }
            GC.Collect(2, GCCollectionMode.Aggressive, blocking: true, compacting: true);
            self.Refresh();
            Console.WriteLine($"[MemoryStageProbe] cycle {cycle} after explicit aggressive compacting collection: private {self.PrivateMemorySize64 / 1048576.0:F1} MiB, gc committed {GC.GetGCMemoryInfo(GCKind.FullBlocking).TotalCommittedBytes / 1048576.0:F1} MiB");
        }
        DrainLarge(cycle, "release");
        ReportSurvivors(cycle);
        ReportGraphSurvivors(cycle);
        ReportGenerationSurvivors(cycle);
    }

    // Mirrors OpenTail.Stingray.Server.ModelRuntime.Dispose: the engine first, then the model when the engine drained.
    private static void Release(OpenTail.Stingray.Server.LoadedEngine loaded)
    {
        loaded.Instance?.Dispose();
        (loaded.Engine as IDisposable)?.Dispose();
        if (loaded.Instance is { } instance
            && instance.Engine is not ContinuousBatchingEngine { DrainedOnDispose: false }
            && instance.Engine is not OpenTail.Stingray.Engine.InferenceEngine { DrainedOnDispose: false })
            instance.Model.Dispose();
    }

    private static Row Sample(int cycle, string stage)
    {
        // STINGRAY_STAGE_PROBE_LOH_COMPACT=1 compacts the large-object heap in the collections below (off by default, so the
        // default probe is unchanged). The runtime's own heap-size and fragmentation figures are printed beside GetTotalMemory.
        if (Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_LOH_COMPACT") == "1")
            System.Runtime.GCSettings.LargeObjectHeapCompactionMode = System.Runtime.GCLargeObjectHeapCompactionMode.CompactOnce;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long managed = GC.GetTotalMemory(forceFullCollection: true);
        var info = GC.GetGCMemoryInfo(GCKind.FullBlocking);
        using var process = Process.GetCurrentProcess();
        process.Refresh();
        var row = new Row(cycle, stage, process.PrivateMemorySize64, process.WorkingSet64, managed);
        Console.WriteLine($"[MemoryStageProbe] cycle {cycle} {stage}: managed {managed / 1048576.0:F1} MiB, gc heap {info.HeapSizeBytes / 1048576.0:F1} MiB, fragmented {info.FragmentedBytes / 1048576.0:F1} MiB, gc committed {info.TotalCommittedBytes / 1048576.0:F1} MiB, private {process.PrivateMemorySize64 / 1048576.0:F1} MiB, threads {process.Threads.Count}");
        return row;
    }

    private static OpenTail.Stingray.Server.OpenTailStingrayServerOptions OptionsFor(string modelPath) => new()
    {
        Backend = OpenTail.Stingray.Server.ServerBackend.Cpu,
        NGpuLayers = 0,
        ContextSize = ContextSize,
        MaxBatchSize = 1,
        ModelPath = modelPath,
    };

    private static void WriteTsv(List<Row> rows)
    {
        string path = Environment.GetEnvironmentVariable("STINGRAY_MEMORY_PROBE_OUT")
            ?? Path.Combine(Path.GetTempPath(), "memory-stage-probe.tsv");
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        var lines = new List<string> { "cycle\tstage\tprivate_bytes\tworking_set_bytes\tmanaged_bytes" };
        foreach (var r in rows)
        {
            lines.Add(string.Join('\t',
                r.Cycle.ToString(CultureInfo.InvariantCulture),
                r.Stage,
                r.PrivateBytes.ToString(CultureInfo.InvariantCulture),
                r.WorkingSetBytes.ToString(CultureInfo.InvariantCulture),
                r.ManagedBytes.ToString(CultureInfo.InvariantCulture)));
        }
        File.WriteAllLines(path, lines);
    }
}
