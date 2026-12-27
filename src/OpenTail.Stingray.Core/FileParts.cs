using Microsoft.Win32.SafeHandles;
using System.Buffers;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Reads a tensor out of a file in parts, on several threads. With the file in the system's cache one thread spends its time copying and on the first touch of new memory, and an SSD answers several
/// requests at once. Windows takes the requests of a plain handle one after the other, so open the file with <see cref="Open"/>.
/// </summary>
public static class FileParts
{
    private const int PartBytes = 4 << 20;

    /// <summary>What a part's bytes become: <paramref name="first"/> is the number of the first element.</summary>
    public delegate void Convert(ReadOnlySpan<byte> stored, int first, int count);

    /// <summary>Opens a file for reading by several threads at once.</summary>
    public static FileStream Open(string path) => new(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 65536, useAsync: true);

    /// <summary>Fills the whole array with what is stored from <paramref name="offset"/>.</summary>
    public static void Fill<T>(SafeFileHandle file, long offset, T[] destination) where T : unmanaged
    {
        int size = Marshal.SizeOf<T>(), each = PartBytes / size;
        InParts(destination.Length, each, (first, count) => Exactly(file, offset + (long)first * size, MemoryMarshal.AsBytes(destination.AsSpan(first, count))));
    }

    /// <summary>Reads <paramref name="elements"/> elements of <paramref name="size"/> bytes and gives them to <paramref name="convert"/>, a part at a time and from several threads.</summary>
    /// <param name="whole">A part begins at a multiple of so many elements, such as a row.</param>
    public static void Read(SafeFileHandle file, long offset, int elements, int size, Convert convert, int whole = 1) =>
        InParts(elements, Math.Max(1, PartBytes / size / whole) * whole, (first, count) =>
        {
            byte[] stored = ArrayPool<byte>.Shared.Rent(count * size);
            try
            {
                Span<byte> bytes = stored.AsSpan(0, count * size);
                Exactly(file, offset + (long)first * size, bytes);
                convert(bytes, first, count);
            }
            finally { ArrayPool<byte>.Shared.Return(stored); }
        });

    private static void InParts(int elements, int each, Action<int, int> part)
    {
        if (elements <= each)
        {
            if (elements > 0) part(0, elements);
            return;
        }
        Parallel.For(0, (int)(((long)elements + each - 1) / each), i => part(i * each, Math.Min(each, elements - i * each)));
    }

    private static void Exactly(SafeFileHandle file, long offset, Span<byte> destination)
    {
        while (destination.Length > 0)
        {
            int read = RandomAccess.Read(file, destination, offset);
            if (read == 0) throw new EndOfStreamException("The file ends inside a tensor.");
            destination = destination[read..];
            offset += read;
        }
    }
}
