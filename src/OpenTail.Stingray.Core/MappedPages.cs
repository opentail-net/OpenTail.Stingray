using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Hints to the system about the pages of a memory-mapped model file: which will be read soon, and which nothing reads any more. The latter are taken out of this
/// process's memory: a weight that was copied to the
/// graphics card or repacked, or a prompt reader that has read its prompt. Nothing is lost: the system keeps the pages as file cache while there is
/// room, other processes are not affected, and reading them again brings them back.
/// </summary>
public static unsafe partial class MappedPages
{
    /// <summary>Releases the pages that hold these bytes. Only a hint: a system that cannot do it leaves the memory as it is.</summary>
    public static void Release(void* data, long bytes)
    {
        if (data is null || bytes <= 0) return;
        if (OperatingSystem.IsWindows())
        {
            // Documented for pages that were never locked: they leave the working set, and the call returns false.
            _ = VirtualUnlock(data, (nuint)bytes);
        }
        else if (OperatingSystem.IsLinux())
        {
            // MADV_PAGEOUT and not MADV_DONTNEED, which would empty the memory if a caller ever passed an ordinary buffer.
            const int pageOut = 21;
            nuint page = (nuint)Environment.SystemPageSize, start = (nuint)data & ~(page - 1);
            _ = madvise((void*)start, (nuint)data + (nuint)bytes - start, pageOut);
        }
    }

    /// <summary>
    /// Asks the system to read these bytes into its file cache. Null and empty regions are passed over. Only a hint, and it never fails.
    /// Windows returns once it has read them, more or less, and does not add them to this process's memory; Linux returns at once.
    /// </summary>
    public static void ReadAhead(ReadOnlySpan<(nint Data, long Bytes)> regions)
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var entries = new MemoryRange[regions.Length];
                int n = 0;
                foreach (var (data, bytes) in regions)
                    if (data != 0 && bytes > 0) entries[n++] = new MemoryRange { Address = data, Bytes = (nuint)bytes };
                if (n == 0) return;
                fixed (MemoryRange* first = entries) _ = PrefetchVirtualMemory(GetCurrentProcess(), (nuint)n, first, 0);
            }
            else if (OperatingSystem.IsLinux())
            {
                const int willNeed = 3;
                long page = Environment.SystemPageSize;
                foreach (var (data, bytes) in regions)
                {
                    if (data == 0 || bytes <= 0) continue;
                    long start = data & ~(page - 1);   // the call wants whole pages
                    _ = posix_madvise((nint)start, (nuint)(bytes + data - start), willNeed);
                }
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
        {
            // A system without the call reads the pages when they are used.
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryRange
    {
        public nint Address;
        public nuint Bytes;
    }

    [LibraryImport("kernel32.dll")]
    private static partial int PrefetchVirtualMemory(nint process, nuint count, MemoryRange* ranges, uint flags);

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentProcess();

    [LibraryImport("libc")]
    private static partial int posix_madvise(nint address, nuint length, int advice);

    [LibraryImport("kernel32.dll")]
    private static partial int VirtualUnlock(void* address, nuint size);

    [LibraryImport("libc")]
    private static partial int madvise(void* address, nuint length, int advice);
}
