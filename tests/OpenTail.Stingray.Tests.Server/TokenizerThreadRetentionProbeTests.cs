using System.Linq;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Server;

/// <summary>
/// Opt-in probe (STINGRAY_RUN_MEMORY_PROBE=1): does tokenizer work (encode and decode, as generation does) keep managed memory per
/// thread it runs on? One Qwen-sized tokenizer is built once. Each cycle runs the same encode and decode work either on a fresh
/// thread (the thread is then finished) or on the test thread. Managed memory is read after a compacting collection.
/// Growth only in the fresh-thread variant would point at per-thread pooled buffers used by the tokenizer.
/// </summary>
public sealed class TokenizerThreadRetentionProbeTests
{
    private const int Vocab = 151_936;
    private const int BaseTokens = 1000;
    private const string Prompt = "The capital of France is a city where the government and the national institutions are located.";

    private static TokenizerSource Source()
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        int mergeCount = Vocab - BaseTokens;
        var tokens = new string[Vocab];
        for (int i = 0; i < BaseTokens; i++) tokens[i] = "b" + i.ToString(inv);
        var merges = new string[mergeCount];
        for (int m = 0; m < mergeCount; m++)
        {
            int left = m % BaseTokens;
            int right = (left + m / BaseTokens + 1) % BaseTokens;
            merges[m] = tokens[left] + " " + tokens[right];
            tokens[BaseTokens + m] = tokens[left] + tokens[right];
        }
        return new TokenizerSource { Tokens = tokens, Merges = merges };
    }

    private static void Work(ITokenizer tokenizer)
    {
        for (int i = 0; i < 20; i++)
        {
            var ids = tokenizer.Encode(Prompt);
            _ = tokenizer.Decode(ids);
            foreach (int id in ids.Take(8)) _ = tokenizer.DecodeBytes(id);
        }
    }

    private static long Collected()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        return GC.GetTotalMemory(forceFullCollection: true);
    }

    private static void Run(bool freshThreads, string label)
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }
        int cycles = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_RESIDUE_PROBE_CYCLES"), out int c) ? c : 6;
        var tokenizer = GgufTokenizer.FromSource(Source());
        long baseline = Collected();
        Console.WriteLine($"[TokThreadProbe] {label} baseline managed {baseline / 1048576.0:F1} MiB");
        for (int cycle = 1; cycle <= cycles; cycle++)
        {
            if (freshThreads)
            {
                var thread = new Thread(() => Work(tokenizer));
                thread.Start();
                thread.Join();
            }
            else
            {
                Work(tokenizer);
            }
            long managed = Collected();
            Console.WriteLine($"[TokThreadProbe] {label} cycle {cycle}: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1} since baseline)");
        }
        GC.KeepAlive(tokenizer);
    }

    // Vocabulary of the given token length and no merges, so the vocabulary JSON reaches the size a real vocabulary produces.
    private static TokenizerSource LongTokenSource(int length)
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        var tokens = new string[Vocab];
        for (int i = 0; i < Vocab; i++)
            tokens[i] = ("t" + i.ToString(inv) + "_").PadRight(length, 'x');
        return new TokenizerSource { Tokens = tokens };
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void BuildOnce(TokenizerSource source, out WeakReference wrapper)
    {
        var tokenizer = GgufTokenizer.FromSource(source);
        wrapper = new WeakReference(tokenizer);
    }

    /// <summary>Builds one tokenizer per cycle from a long-token vocabulary (STINGRAY_TOKEN_LEN, default 60) and reports managed memory.</summary>
    [Fact]
    public void Build_LongTokenVocabulary_RetainsNothingPerBuild()
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }
        int length = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_TOKEN_LEN"), out int l) ? l : 60;
        var source = LongTokenSource(length);
        long baseline = Collected();
        Console.WriteLine($"[LongTokenBuild] token length {length} baseline managed {baseline / 1048576.0:F1} MiB");
        for (int cycle = 1; cycle <= 6; cycle++)
        {
            BuildOnce(source, out var weak);
            long managed = Collected();
            Console.WriteLine($"[LongTokenBuild] token length {length} build {cycle}: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1}), wrapper alive {weak.IsAlive}");
        }
    }

    /// <summary>
    /// Each cycle runs the encode and decode work on a new thread that is kept alive afterwards (not joined and finished), so any
    /// per-thread cache the work leaves behind stays reachable. Growth of about 7.5 MB per thread would be the ArrayPool byte cache
    /// that the query named SharedArrayPoolThreadLocalArray.
    /// </summary>
    [Fact]
    public void Tokenizer_OnPersistentThreads_GrowthPerThread()
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }
        var tokenizer = GgufTokenizer.FromSource(Source());
        long baseline = Collected();
        Console.WriteLine($"[TokPersistent] baseline managed {baseline / 1048576.0:F1} MiB");
        var keep = new List<(Thread Thread, ManualResetEventSlim Stop)>();
        for (int cycle = 1; cycle <= 6; cycle++)
        {
            var done = new ManualResetEventSlim(false);
            var stop = new ManualResetEventSlim(false);
            var thread = new Thread(() => { Work(tokenizer); done.Set(); stop.Wait(); });
            thread.Start();
            done.Wait();
            keep.Add((thread, stop));
            long managed = Collected();
            Console.WriteLine($"[TokPersistent] thread {cycle} alive: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1})");
        }
        foreach (var (thread, stop) in keep) { stop.Set(); thread.Join(); }
        GC.KeepAlive(tokenizer);
    }

    [Fact]
    public void Tokenizer_OnFreshThreads_RetainsNothingPerThread()
    {
        Run(freshThreads: true, label: "fresh-thread");
    }

    [Fact]
    public void Tokenizer_OnOneThread_RetainsNothingPerCycle()
    {
        Run(freshThreads: false, label: "same-thread");
    }
}

/// <summary>
/// Opt-in probe (STINGRAY_RUN_MEMORY_PROBE=1): builds a tokenizer on a new thread each cycle, and keeps that thread alive. Growth per
/// thread would mean the build leaves a per-thread pooled buffer behind (the ArrayPool byte cache the dump showed on live threads).
/// </summary>
public sealed class TokenizerBuildOnPersistentThreadsProbeTests
{
    private const int Vocab = 151_936;

    private static TokenizerSource Source(string family)
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        var tokens = new string[Vocab];
        for (int i = 0; i < Vocab; i++) tokens[i] = ("t" + i.ToString(inv) + "_").PadRight(40, 'x');
        return new TokenizerSource { Tokens = tokens, ModelFamily = family };
    }

    private static long Collected()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        return GC.GetTotalMemory(forceFullCollection: true);
    }

    [Fact]
    public void BuildTokenizer_OnPersistentThreads_GrowthPerThread()
    {
        RunPersistent(family: "", label: "stream branch");
    }

    /// <summary>Gemma-family vocabularies take the in-memory BpeOptions branch, which never opens a JSON stream.</summary>
    [Fact]
    public void BuildTokenizer_InMemoryBranch_OnPersistentThreads_GrowthPerThread()
    {
        RunPersistent(family: "gemma", label: "in-memory branch");
    }

    /// <summary>Builds the tokenizer on a fresh thread that is joined before the next build (the candidate fix): retention should be flat.</summary>
    [Fact]
    public void BuildTokenizer_OnFreshJoinedThreads_GrowthPerBuild()
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }
        var source = Source("");
        long baseline = Collected();
        Console.WriteLine($"[BuildFresh] baseline managed {baseline / 1048576.0:F1} MiB");
        for (int cycle = 1; cycle <= 6; cycle++)
        {
            GgufTokenizer? built = null;
            var thread = new Thread(() => built = GgufTokenizer.FromSource(source));
            thread.Start();
            thread.Join();
            GC.KeepAlive(built);
            long managed = Collected();
            Console.WriteLine($"[BuildFresh] build {cycle} on a joined thread: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1})");
        }
    }

    private static void RunPersistent(string family, string label)
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }
        var source = Source(family);
        long baseline = Collected();
        Console.WriteLine($"[BuildPersistent {label}] baseline managed {baseline / 1048576.0:F1} MiB");
        var keep = new List<(Thread Thread, ManualResetEventSlim Stop)>();
        for (int cycle = 1; cycle <= 6; cycle++)
        {
            var done = new ManualResetEventSlim(false);
            var stop = new ManualResetEventSlim(false);
            var thread = new Thread(() => { _ = GgufTokenizer.FromSource(source); done.Set(); stop.Wait(); });
            thread.Start();
            done.Wait();
            keep.Add((thread, stop));
            long managed = Collected();
            Console.WriteLine($"[BuildPersistent {label}] thread {cycle} alive: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1})");
        }
        foreach (var (thread, stop) in keep) { stop.Set(); thread.Join(); }
    }
}
