namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>
/// Gives back the large arrays of a piece of a recording once it is written down. Left alone, .NET lets them pile up in proportion to the large arrays that stay, which are the weights: on a
/// long recording Whisper medium came to 2.8 GB instead of 2.1. Clearing up takes 10 to 20 ms, for 30 seconds of sound (Ryzen 7 5700G, 2027-01-01).
/// </summary>
internal static class SpentMemory
{
    private const long WorthIt = 64L << 20;
    private static long _allocatedBefore;

    /// <summary>Call it after each piece; it does nothing until enough has been used since the last time.</summary>
    public static void Release()
    {
        long now = GC.GetTotalAllocatedBytes(), before = Volatile.Read(ref _allocatedBefore);
        if (now - before < WorthIt || Interlocked.CompareExchange(ref _allocatedBefore, now, before) != before) return;
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: false);
    }
}
