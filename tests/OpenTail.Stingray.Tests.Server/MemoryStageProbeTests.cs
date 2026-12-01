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
        var rows = new List<Row>();
        rows.Add(Sample(0, "start"));
        for (int cycle = 1; cycle <= cycles; cycle++)
        {
            rows.Add(Sample(cycle, "before_load"));
            await LoadGenerateReleaseAsync(path!, cycle, rows);
        }
        WriteTsv(rows);
    }

    // Kept in its own method so the loaded engine is not a live local of the probe when the release stage is sampled.
    private static async Task LoadGenerateReleaseAsync(string modelPath, int cycle, List<Row> rows)
    {
        var loaded = OpenTail.Stingray.Server.InferenceEngineLoader.Load(OptionsFor(modelPath));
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
        rows.Add(Sample(cycle, "after_generate"));

        Release(loaded);
        loaded = null!;
        rows.Add(Sample(cycle, "after_release"));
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
