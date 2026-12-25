using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion;

/// <summary>Single rows of a weight table, such as the embedding of a word, read where the file is mapped.</summary>
internal static class WeightRows
{
    public static unsafe void Read(IWeightLoader weights, string table, int row, Span<float> values)
    {
        var (data, dtype, rows) = Find(weights, table, values.Length);
        if ((uint)row >= (uint)rows) throw new ArgumentOutOfRangeException(nameof(row), row, $"not in {table}");
        long rowBytes = Bytes(dtype, values.Length);
        Dequantize.ToFloat32(new ReadOnlySpan<byte>((byte*)data + row * rowBytes, (int)rowBytes), values, dtype, values.Length);
    }

    /// <summary>Several rows [rows, width], one after another.</summary>
    public static float[] Read(IWeightLoader weights, string table, ReadOnlySpan<int> rows, int width)
    {
        var values = new float[rows.Length * width];
        for (int i = 0; i < rows.Length; i++) Read(weights, table, rows[i], values.AsSpan(i * width, width));
        return values;
    }

    /// <summary>The products of a state with consecutive rows of a table, beginning with row <paramref name="first"/>.</summary>
    public static unsafe void Scores(IWeightLoader weights, string table, ReadOnlySpan<float> state, int first, Span<float> scores)
    {
        var (data, dtype, rows) = Find(weights, table, state.Length);
        if (first < 0 || first + scores.Length > rows) throw new ArgumentOutOfRangeException(nameof(first), first, $"not in {table}");
        fixed (float* from = state, to = scores)
            SimdKernels.MatVec(to, (byte*)data + first * Bytes(dtype, state.Length), from, scores.Length, state.Length, dtype);
    }

    private static long Bytes(DType dtype, int width) => DTypeInfo.ByteSize(width, dtype);

    private static unsafe (nint Data, DType Type, int Rows) Find(IWeightLoader weights, string table, int width)
    {
        nint data;
        long bytes;
        DType dtype;
        if (weights is SafetensorsLoader file)
        {
            if (!file.TryGetMappedPointer(table, out byte* mapped, out bytes, out string type)) throw new KeyNotFoundException($"{table} not found");
            data = (nint)mapped;
            dtype = type switch
            {
                "BF16" => DType.BFloat16,
                "F16" => DType.Float16,
                "F32" => DType.Float32,
                _ => throw new NotSupportedException($"{table} is {type}"),
            };
        }
        else if (!weights.TryGetRaw(table, out data, out bytes, out dtype, out _, out _))
        {
            throw new KeyNotFoundException($"{table} not found");
        }
        return (data, dtype, (int)(bytes / Bytes(dtype, width)));
    }
}
