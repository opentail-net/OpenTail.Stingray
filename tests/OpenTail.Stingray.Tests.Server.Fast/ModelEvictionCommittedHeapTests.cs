namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// Evicting a model must hand its managed memory back. The committed free space that a released model's arrays leave behind is
/// returned only by an aggressive compacting collection, so <see cref="ModelRuntimeManager"/> runs one after it disposes evicted
/// runtimes. Measured with the stage probe on a real model (2026-12-01): ordinary collections left 44 to 66 MiB committed after a
/// release; after the aggressive collection, 1.0 MiB.
/// </summary>
[Collection(ModelEvictionCommittedHeapCollection.Name)]
public sealed class ModelEvictionCommittedHeapTests
{
    private const long MiB = 1024 * 1024;

    [Fact]
    public async Task SingleSlot_EvictingALargeModel_ReturnsItsCommittedHeap()
    {
        using var manager = new ModelRuntimeManager(id => Load(id.Value), ModelResidencyMode.SingleSlot);

        // The process holds other live memory (other tests share it), so the check is the change across the eviction, not the total.
        GC.Collect(2, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        long before = GC.GetGCMemoryInfo(GCKind.FullBlocking).TotalCommittedBytes;

        await AcquireAndIdleAsync(manager, "a");
        using var hb = await manager.AcquireAsync(new ModelId("b")); // evicts "a"

        // An ordinary full collection, as the server runs between requests. It must not be what releases the memory.
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        long after = GC.GetGCMemoryInfo(GCKind.FullBlocking).TotalCommittedBytes;
        long retained = after - before;
        Assert.True(retained < 8 * MiB,
            $"committed heap grew by {retained / (double)MiB:F1} MiB across evicting a 48 MiB model; expected under 8 MiB");
    }

    // Acquires and releases a model in its own frame, so no local of the test keeps the evicted runtime reachable.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static async Task AcquireAndIdleAsync(ModelRuntimeManager manager, string name)
    {
        var handle = await manager.AcquireAsync(new ModelId(name));
        handle.Dispose();
    }

    // Only the evicted model "a" holds memory. The replacement "b" stays small, so the committed heap read after the eviction is what
    // the eviction left behind and not b's own weights.
    private static LoadedEngine Load(string modelId) =>
        new(new BallastEngine(modelId, modelId == "a" ? 48 : 0), "qwen2", null);

    // Holds the given number of arrays of 1 MiB (large-object heap) until disposed, the way a model's weights do.
    private sealed class BallastEngine : IInferenceEngine, IDisposable
    {
        private byte[][]? _ballast;

        public BallastEngine(string modelId, int ballastArrays)
        {
            ModelId = modelId;
            _ballast = new byte[ballastArrays][];
            for (int i = 0; i < _ballast.Length; i++) _ballast[i] = new byte[MiB];
        }

        public string ModelId { get; }
        public int QueueDepth => 0;
        public int ActiveRequests => 0;
        public bool PrefixCacheEnabled => false;
        public long PrefillTokensReused => 0;
        public int BallastArrays => _ballast?.Length ?? 0;

        public void Dispose() => _ballast = null;

        public async IAsyncEnumerable<GenerateChunk> GenerateChunksAsync(
            string prompt, SamplingParams sp, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default,
            string? canonicalHistoryPrefix = null)
        {
            await Task.Yield();
            yield return new GenerateChunk(GenerateChunkKind.Text, "ok");
        }
    }
}

// The assertion reads process-wide GC state, so these tests must not run beside other collections.
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class ModelEvictionCommittedHeapCollection
{
    public const string Name = "ModelEvictionCommittedHeap (process-wide GC)";
}
