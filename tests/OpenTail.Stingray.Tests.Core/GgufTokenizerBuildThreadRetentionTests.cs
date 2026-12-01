using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>
/// Building a tokenizer must not leave pooled byte buffers on the thread that asked for it. Microsoft.ML.Tokenizers reads the
/// vocabulary JSON through <c>ArrayPool&lt;byte&gt;.Shared</c>, and the pool keeps returned buffers in the calling thread's slot.
/// Model loads run on reused thread-pool workers, so without the short-lived build thread each new worker that built a
/// tokenizer kept about 16 MiB for the life of the process (measured on a 151,936-token vocabulary).
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class GgufTokenizerBuildThreadRetentionCollection
{
    public const string Name = "GgufTokenizerBuildThreadRetention";
}

[Collection(GgufTokenizerBuildThreadRetentionCollection.Name)]
public sealed class GgufTokenizerBuildThreadRetentionTests
{
    private const int Vocab = 151_936;
    private const long MiB = 1024 * 1024;

    private static TokenizerSource VocabularySource()
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        var tokens = new string[Vocab];
        for (int i = 0; i < Vocab; i++) tokens[i] = ("t" + i.ToString(inv) + "_").PadRight(40, 'x');
        return new TokenizerSource { Tokens = tokens };
    }

    private static long Collected()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        return GC.GetTotalMemory(forceFullCollection: true);
    }

    // The result is discarded inside this method, so nothing on the caller keeps the tokenizer alive.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void BuildAndDrop(TokenizerSource source)
    {
        _ = GgufTokenizer.FromSource(source);
    }

    [Fact]
    public void Build_OnLongLivedCallerThreads_LeavesNoPooledBuffersOnTheCallers()
    {
        var source = VocabularySource();
        long baseline = Collected();
        var callers = new List<(Thread Thread, ManualResetEventSlim Release)>();
        try
        {
            for (int i = 0; i < 4; i++)
            {
                var ready = new ManualResetEventSlim(false);
                var release = new ManualResetEventSlim(false);
                var thread = new Thread(() =>
                {
                    BuildAndDrop(source);
                    ready.Set();
                    release.Wait();
                });
                thread.Start();
                ready.Wait();
                callers.Add((thread, release));
            }

            long grown = Collected() - baseline;
            Assert.True(grown < 8 * MiB,
                $"four live caller threads that each built one tokenizer grew managed memory by {grown / (double)MiB:F1} MiB " +
                "(about 16 MiB per caller is the pooled-buffer retention this test guards against)");
        }
        finally
        {
            foreach (var (thread, release) in callers)
            {
                release.Set();
                thread.Join();
            }
        }
    }

    [Fact]
    public void Build_WhenConstructionFails_RethrowsOnTheCaller()
    {
        var empty = new TokenizerSource { Tokens = Array.Empty<string>() };
        Assert.Throws<InvalidDataException>(() => GgufTokenizer.FromSource(empty));
    }
}
