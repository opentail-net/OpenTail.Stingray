using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Takes pages of a memory-mapped model file out of this process's memory when nothing reads them any more: a weight that was copied to the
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

    [LibraryImport("kernel32.dll")]
    private static partial int VirtualUnlock(void* address, nuint size);

    [LibraryImport("libc")]
    private static partial int madvise(void* address, nuint length, int advice);
}
