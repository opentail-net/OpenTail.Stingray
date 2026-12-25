using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Cpu;

/// <summary>
/// Physical core count, the most threads the spin pool uses. It was also the default of <see cref="SimdKernels.CpuThreads"/> from October to December 2026.
/// Falls back to <see cref="Environment.ProcessorCount"/> whenever the topology cannot be read.
/// </summary>
public static partial class CpuTopology
{
    private static readonly Lazy<int> s_physicalCores = new(Detect);

    /// <summary>Number of physical cores (SMT siblings counted once), or the logical count if unknown.</summary>
    public static int PhysicalCores => s_physicalCores.Value;

    private static int Detect()
    {
        int logical = Environment.ProcessorCount;
        int cores = 0;
        try
        {
            if (OperatingSystem.IsWindows()) cores = WindowsCoreCount();
            else if (OperatingSystem.IsLinux()) cores = LinuxCoreCount();
        }
        catch
        {
            cores = 0;
        }
        return cores > 0 && cores <= logical ? cores : logical;
    }

    private const int RelationProcessorCore = 0;

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool GetLogicalProcessorInformationEx(int relationshipType, byte* buffer, ref uint returnedLength);

    private static unsafe int WindowsCoreCount()
    {
        uint len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, null, ref len);
        if (len == 0) return 0;
        var buf = new byte[len];
        fixed (byte* p = buf)
        {
            if (!GetLogicalProcessorInformationEx(RelationProcessorCore, p, ref len)) return 0;
            // Each SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record starts with
            // { int Relationship; uint Size; ... }; one record per physical core.
            int count = 0;
            for (uint off = 0; off + 8 <= len;)
            {
                uint size = *(uint*)(p + off + 4);
                if (size == 0) break;
                if (*(int*)(p + off) == RelationProcessorCore) count++;
                off += size;
            }
            return count;
        }
    }

    private static int LinuxCoreCount()
    {
        var seen = new HashSet<string>();
        foreach (var dir in Directory.EnumerateDirectories("/sys/devices/system/cpu", "cpu*"))
        {
            string topo = Path.Combine(dir, "topology");
            string coreFile = Path.Combine(topo, "core_id"), pkgFile = Path.Combine(topo, "physical_package_id");
            if (!File.Exists(coreFile) || !File.Exists(pkgFile)) continue;
            seen.Add(File.ReadAllText(pkgFile).Trim() + ":" + File.ReadAllText(coreFile).Trim());
        }
        return seen.Count;
    }
}
