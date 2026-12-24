using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Core;

/// <summary>How much of the machine's memory is free.</summary>
public static partial class PhysicalMemory
{
    /// <summary>Physical memory available to new allocations right now (Windows <c>GlobalMemoryStatusEx</c>
    /// <c>ullAvailPhys</c>, which includes the reclaimable standby cache; Linux <c>MemAvailable</c>). Falls back to
    /// the GC's total when neither is readable.</summary>
    public static unsafe long AvailableBytes()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var status = new MemoryStatusEx { Length = (uint)sizeof(MemoryStatusEx) };
                if (GlobalMemoryStatusEx(ref status) != 0) return (long)status.AvailPhys;
            }
            else if (OperatingSystem.IsLinux())
            {
                foreach (var line in File.ReadLines("/proc/meminfo"))
                    if (line.StartsWith("MemAvailable:", StringComparison.Ordinal)
                        && long.TryParse(line.AsSpan(13).Trim().TrimEnd("kB").Trim(), out long kb))
                        return kb * 1024;
            }
        }
        catch
        {
            // Fall through to the GC's view.
        }
        return GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhys;
        public ulong AvailPhys;
        public ulong TotalPageFile;
        public ulong AvailPageFile;
        public ulong TotalVirtual;
        public ulong AvailVirtual;
        public ulong AvailExtendedVirtual;
    }

    [LibraryImport("kernel32.dll", EntryPoint = "GlobalMemoryStatusEx")]
    private static partial int GlobalMemoryStatusEx(ref MemoryStatusEx buffer);
}
