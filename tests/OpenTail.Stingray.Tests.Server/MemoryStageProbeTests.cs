using System.Diagnostics;
using System.Globalization;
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
    private const int MaxNewTokens = 8;
    private const int ContextSize = 2048;
    private const string Prompt = "The capital of France is";

    private sealed record Row(int Cycle, string Stage, long PrivateBytes, long WorkingSetBytes, long ManagedBytes);

    [Fact]
    public async Task LoadGenerateRelease_ManagedAndPrivateBytesPerStage_Probe()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") == "1", "set STINGRAY_RUN_MEMORY_PROBE=1 to run this probe");
        string? path = OpenTail.Stingray.Engine.Verification.ModelLocator.FindDeep("qwen2.5-0.5b-instruct-q4_k_m.gguf");
        Assert.SkipUnless(path is not null, "the probe model was not found under a models folder");

        int cycles = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_CYCLES"), out int c) ? c : 6;
        // Optional pause for a heap dump: after the release sample of cycle STINGRAY_STAGE_PROBE_PAUSE_AFTER_CYCLE, the probe writes its
        // process id to <STINGRAY_STAGE_PROBE_PAUSE_FILE>.pid and waits (up to 15 minutes) for <...>.go to exist. That sample follows a
        // compacting collection, so the dump sees the managed heap as the probe measured it.
        string? pauseFile = Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_PAUSE_FILE");
        int pauseAfter = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_PAUSE_AFTER_CYCLE"), out int pa) ? pa : 0;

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

    private static void ReportSurvivors(int cycle)
    {
        for (int i = 0; i < s_weak.Count; i++)
        {
            var (c, name, weak) = s_weak[i];
            if (c > cycle) continue;
            Console.WriteLine($"[MemoryStageProbe] survivor check after cycle {cycle}: cycle {c} {name} alive={weak.IsAlive}");
        }
    }

    // Kept in its own method so the loaded engine is not a live local of the probe when the release stage is sampled.
    private static async Task LoadGenerateReleaseAsync(string modelPath, int cycle, List<Row> rows)
    {
        var loaded = OpenTail.Stingray.Server.InferenceEngineLoader.Load(OptionsFor(modelPath));
        TrackComponents(loaded, cycle);
        rows.Add(Sample(cycle, "after_load"));

        // STINGRAY_STAGE_PROBE_NO_GENERATE=1 skips the generation stage, to separate the load's retention from generation's.
        if (Environment.GetEnvironmentVariable("STINGRAY_STAGE_PROBE_NO_GENERATE") != "1")
        {
            var sp = new SamplingParams { Temperature = 0f, MaxNewTokens = MaxNewTokens };
            int tokens = 0;
            await foreach (var chunk in loaded.Engine.GenerateChunksAsync(Prompt, sp))
            {
                if (chunk.Kind is GenerateChunkKind.Usage or GenerateChunkKind.Stop) continue;
                tokens++;
            }
            if (tokens == 0) throw new InvalidOperationException("the probe generation produced no tokens");
        }
        // The consumer's last continuation can run inline inside the engine's teardown (its finally releases a gate). Wait on the
        // thread pool so the engine's frames have unwound before anything is sampled; otherwise the probe holds the engine alive.
        await Task.Delay(200);
        rows.Add(Sample(cycle, "after_generate"));

        Release(loaded);
        loaded = null!;
        rows.Add(Sample(cycle, "after_release"));
        ReportSurvivors(cycle);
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
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        long managed = GC.GetTotalMemory(forceFullCollection: true);
        using var process = Process.GetCurrentProcess();
        process.Refresh();
        var row = new Row(cycle, stage, process.PrivateMemorySize64, process.WorkingSet64, managed);
        Console.WriteLine($"[MemoryStageProbe] cycle {cycle} {stage}: managed {managed / 1048576.0:F1} MiB, private {process.PrivateMemorySize64 / 1048576.0:F1} MiB, threads {process.Threads.Count}");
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
