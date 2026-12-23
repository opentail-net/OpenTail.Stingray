using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using Xunit;

namespace OpenTail.Stingray.Tests.Core;

/// <summary>Releasing the pages of a mapped weight file: they leave this process's memory, and reading them again gives the same bytes.</summary>
public sealed unsafe partial class MappedPagesTests
{
    private const int PageBytes = 4096;

    [Fact]
    public void ReleasedPages_LeaveMemoryAndReadTheSameAgain()
    {
        string path = Path.Combine(Path.GetTempPath(), $"stingray-pages-{Guid.NewGuid():N}.safetensors");
        try
        {
            const int count = 4 << 20;   // 16 MB of 32-bit numbers
            byte[] header = System.Text.Encoding.UTF8.GetBytes("{\"w\":{\"dtype\":\"F32\",\"shape\":[" + count + "],\"data_offsets\":[0," + count * 4L + "]}}");
            var values = new float[count];
            for (int i = 0; i < count; i++) values[i] = i;
            using (var file = File.Create(path))
            {
                file.Write(BitConverter.GetBytes((long)header.Length));
                file.Write(header);
                file.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            }

            using var weights = SafetensorsLoader.Open(path);
            Assert.True(weights.TryGetMappedPointer("w", out byte* data, out long bytes, out _));
            Assert.True(new ReadOnlySpan<byte>(data, (int)bytes).SequenceEqual(MemoryMarshal.AsBytes(values.AsSpan())));
            Assert.True(PagesInMemory(data, bytes) is -1 or > 4000, "reading the file should have brought it into memory");

            ((IWeightLoader)weights).ReleasePages();

            Assert.True(PagesInMemory(data, bytes) is -1 or < 100, "the released pages should have left this process's memory");
            Assert.True(new ReadOnlySpan<byte>(data, (int)bytes).SequenceEqual(MemoryMarshal.AsBytes(values.AsSpan())));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void OrdinaryMemory_KeepsItsContents()
    {
        var values = new byte[8 << 20];
        new Random(1).NextBytes(values);
        var copy = (byte[])values.Clone();
        fixed (byte* p = values) MappedPages.Release(p, values.Length);
        Assert.Equal(copy, values);
        MappedPages.Release(null, 100);
    }

    /// <summary>How many pages of the range are in this process's memory; -1 where the system is not asked.</summary>
    private static int PagesInMemory(byte* data, long bytes)
    {
        if (!OperatingSystem.IsWindows()) return -1;
        var pages = new PageInfo[bytes / PageBytes];
        for (int i = 0; i < pages.Length; i++) pages[i].Address = (nint)(data + (long)i * PageBytes);
        fixed (PageInfo* p = pages)
            Assert.NotEqual(0, QueryWorkingSetEx(-1, p, (uint)(pages.Length * sizeof(PageInfo))));
        return pages.Count(x => (x.Flags & 1) != 0);
    }

    private struct PageInfo
    {
        public nint Address;
        public nuint Flags;
    }

    [LibraryImport("psapi.dll")]
    private static partial int QueryWorkingSetEx(nint process, PageInfo* pages, uint bytes);
}
