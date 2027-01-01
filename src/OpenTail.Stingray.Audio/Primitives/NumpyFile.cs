using System.Buffers.Binary;
using System.Globalization;

namespace OpenTail.Stingray.Audio.Primitives;

/// <summary>Reads NumPy's <c>.npy</c> files, the form in which several voices come.</summary>
internal static class NumpyFile
{
    /// <summary>A little-endian float32 array in C order that must hold <paramref name="count"/> values.</summary>
    public static float[] ReadFloats(string path, int count)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        byte[] npy = File.ReadAllBytes(path);
        var (type, fortran, shape, start) = ReadHeader(npy, name);
        if (type != "<f4" || (fortran && shape.Length > 1) || shape.Aggregate(1L, (product, size) => product * size) != count || npy.Length - start < count * 4L)
            throw new InvalidDataException($"'{name}.npy' holds {type} values of shape {FormatShape(shape)} instead of {count} float32 values.");
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = BinaryPrimitives.ReadSingleLittleEndian(npy.AsSpan(start + i * 4));
        return values;
    }

    /// <summary>What the header says, and where the data begins.</summary>
    public static (string Type, bool Fortran, int[] Shape, int Start) ReadHeader(ReadOnlySpan<byte> npy, string name)
    {
        ReadOnlySpan<byte> magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
        if (npy.Length < 12 || !npy[..6].SequenceEqual(magic))
            throw new InvalidDataException($"'{name}.npy' is not a NumPy array (bad magic).");

        int headerStart, headerLength;
        switch (npy[6])
        {
            case 1:
                headerLength = BinaryPrimitives.ReadUInt16LittleEndian(npy.Slice(8));
                headerStart = 10;
                break;
            case 2:
            case 3:
                uint length = BinaryPrimitives.ReadUInt32LittleEndian(npy.Slice(8));
                if (length > npy.Length) throw new InvalidDataException($"'{name}.npy': header length {length} runs past the member.");
                headerLength = (int)length;
                headerStart = 12;
                break;
            default:
                throw new InvalidDataException($"'{name}.npy': unsupported .npy version {npy[6]}.{npy[7]}.");
        }
        if ((long)headerStart + headerLength > npy.Length)
            throw new InvalidDataException($"'{name}.npy': header runs past the member.");
        string header = Encoding.Latin1.GetString(npy.Slice(headerStart, headerLength));
        int dataStart = headerStart + headerLength;

        string type = HeaderField(header, "'descr': '", "'", name);
        bool fortran = HeaderField(header, "'fortran_order': ", ",", name) switch
        {
            "True" => true,
            "False" => false,
            var other => throw new InvalidDataException($"'{name}.npy': fortran_order '{other}' is not True or False."),
        };

        return (type, fortran, ParseShape(HeaderField(header, "'shape': (", ")", name), name), dataStart);
    }

    private static string HeaderField(string header, string key, string end, string name)
    {
        int start = header.IndexOf(key, StringComparison.Ordinal);
        if (start < 0) throw new InvalidDataException($"'{name}.npy': header has no {key.Trim()} field.");
        start += key.Length;
        int stop = header.IndexOf(end, start, StringComparison.Ordinal);
        if (stop < 0) throw new InvalidDataException($"'{name}.npy': header field {key.Trim()} is not terminated.");
        return header[start..stop].Trim();
    }

    private static int[] ParseShape(string text, string name)
    {
        var parts = text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var shape = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out shape[i]) || shape[i] < 0)
                throw new InvalidDataException($"'{name}.npy': shape entry '{parts[i]}' is not a size.");
        }
        return shape;
    }

    public static string FormatShape(int[] shape) => "(" + string.Join(", ", shape) + ")";
}
