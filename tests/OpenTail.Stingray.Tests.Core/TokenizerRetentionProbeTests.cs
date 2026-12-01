using System.Reflection;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Opt-in probe (STINGRAY_RUN_MEMORY_PROBE=1): does building a GGUF tokenizer retain managed memory after the tokenizer is dropped?
/// Builds a Qwen-sized synthetic tokenizer repeatedly, forces a compacting full collection after each build, and records the
/// managed total. A weak reference to the inner tokenizer shows whether it survives collection. Growth of several MB per build
/// with the inner tokenizer still alive would point at the vocabulary and merges buffers that the load path creates.
/// </summary>
public sealed class TokenizerRetentionProbeTests
{
    private const int Vocab = 151_936;
    private readonly ITestOutputHelper _output;

    public TokenizerRetentionProbeTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private void Log(string s)
    {
        _output.WriteLine(s);
        Console.WriteLine(s);
    }

    private static TokenizerSource Source()
    {
        var tokens = new string[Vocab];
        for (int i = 0; i < Vocab; i++) tokens[i] = "t" + i.ToString(System.Globalization.CultureInfo.InvariantCulture);
        // No merges: the merge results must exist in the vocabulary, and the vocabulary size is what sizes the load-time buffers.
        return new TokenizerSource { Tokens = tokens };
    }

    private static long Collected()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        return GC.GetTotalMemory(forceFullCollection: true);
    }

    private static object? InnerOf(GgufTokenizer tokenizer)
    {
        var field = typeof(GgufTokenizer).GetField("_inner", BindingFlags.NonPublic | BindingFlags.Instance);
        return field?.GetValue(tokenizer);
    }

    // The tokenizer is created and dropped inside this method, so no local of the caller keeps it reachable.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void BuildOnce(TokenizerSource source, out WeakReference wrapper, out WeakReference? inner)
    {
        var tokenizer = GgufTokenizer.FromSource(source);
        wrapper = new WeakReference(tokenizer);
        var innerObject = InnerOf(tokenizer);
        inner = innerObject is null ? null : new WeakReference(innerObject);
    }

    [Fact]
    public void BuildingAGgufTokenizer_DoesNotRetainMemoryAfterDrop()
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_RUN_MEMORY_PROBE") != "1")
        {
            Assert.Skip("opt-in probe: set STINGRAY_RUN_MEMORY_PROBE=1");
        }

        var source = Source();
        int cycles = int.TryParse(Environment.GetEnvironmentVariable("STINGRAY_RESIDUE_PROBE_CYCLES"), out int c) ? c : 6;

        long baseline = Collected();
        Log($"[TokenizerRetention] baseline managed {baseline / 1048576.0:F1} MiB");
        for (int i = 1; i <= cycles; i++)
        {
            BuildOnce(source, out var weakWrapper, out var weakInner);
            long managed = Collected();
            Log($"[TokenizerRetention] build {i}: managed {managed / 1048576.0:F1} MiB (+{(managed - baseline) / 1048576.0:F1} since baseline), " +
                $"wrapper alive {weakWrapper.IsAlive}, inner alive {weakInner?.IsAlive ?? false}, inner type {weakInner?.Target?.GetType().FullName ?? "none"}");
        }
    }
}
