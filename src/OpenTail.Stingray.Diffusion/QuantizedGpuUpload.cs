using System.Runtime.InteropServices;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>Raw GGUF tensor access (e.g. <see cref="IWeightLoader.TryGetRaw"/>), used to keep
/// block-quantized weights quantized on the GPU.</summary>
public delegate bool RawWeightSource(string name, out nint data, out long byteLen, out DType dtype, out int rows, out int cols);

/// <summary>
/// Shared "upload this weight still quantized" step for the diffusion GPU weight uploaders.
/// When the backend's Sgemm consumes raw K-quant blocks (Vulkan: dequant-in-shader
/// SgemmQ*K / MatVecDqQ*K / SgemmSiluGateQ*K), a Q4_0/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 tensor is uploaded as its GGUF
/// bytes (3.4-8.5 bits per weight instead of 16) and never dequantized on the host.
/// The file's own pages are released after the copy, so that a model does not occupy memory twice.
/// </summary>
internal static class QuantizedGpuUpload
{
    public static bool IsSupported(DType dtype) => dtype is DType.Q4_0 or DType.Q3_K or DType.Q4_K or DType.Q5_K or DType.Q6_K or DType.Q8_0;

    /// <summary>Returns the raw-quantized tensor, or null when the caller should take its normal
    /// FP16/BF16/FP32 path (unsupported dtype or shape, backend without quantized Sgemm, or
    /// <paramref name="disableEnvVar"/> set to "1").</summary>
    public static unsafe CoreTensor? TryUpload(IComputeBackend backend, RawWeightSource? raw, string name,
        TensorShape shape, string? disableEnvVar = null)
    {
        if (raw is null || !backend.SupportsQuantizedSgemm
            || disableEnvVar is not null && Environment.GetEnvironmentVariable(disableEnvVar) == "1")
            return null;
        if (!raw(name, out nint data, out long len, out DType dt, out int rows, out int cols)
            || !IsSupported(dt) || rows != shape.Dims[0] || cols != shape.Dims[1] || cols % 256 != 0)
            return null;
        var stored = backend.UploadRaw(new ReadOnlySpan<byte>((void*)data, checked((int)len)), shape, dt);
        MappedPages.Release((void*)data, len);
        return stored;
    }

    /// <summary>Returns a BF16 matrix of a mapped safetensors file as it is stored, or null when the file or the device has no such thing.</summary>
    /// <param name="asHalf">Convert to half precision, in the same memory, where the device multiplies that fastest. Values keep all their digits down to 0.00006,
    /// and smaller ones round to a multiple of 0.00000006.</param>
    public static unsafe CoreTensor? TryUploadBf16(IComputeBackend backend, IWeightLoader? weights, string name, TensorShape shape, bool asHalf = false)
    {
        if (!backend.SupportsBf16WeightSgemm || weights is not SafetensorsLoader file
            || !file.TryGetMappedPointer(name, out byte* data, out long bytes, out string type)
            || type != "BF16" || bytes != shape.ElementCount * 2 || shape.ElementCount > int.MaxValue)
            return null;
        var stored = asHalf && backend.BestSgemmPrecision == SgemmPrecision.Fp16
            ? backend.UploadHalf(shape, (first, part) => HalfFromBf16((ushort*)data + first, part))
            : backend.UploadBf16(new ReadOnlySpan<ushort>(data, (int)shape.ElementCount), shape);
        MappedPages.Release(data, bytes);
        return stored;
    }

    private static unsafe void HalfFromBf16(ushort* source, Span<Half> result)
    {
        Span<uint> bits = stackalloc uint[1024];
        for (int at = 0; at < result.Length; at += bits.Length)
        {
            var row = bits[..Math.Min(bits.Length, result.Length - at)];
            TensorPrimitives.ConvertTruncating(new ReadOnlySpan<ushort>(source + at, row.Length), row);
            TensorPrimitives.ShiftLeft(row, 16, row);
            TensorPrimitives.ConvertToHalf(MemoryMarshal.Cast<uint, float>(row), result.Slice(at, row.Length));
        }
    }

    /// <summary>A weight matrix as the file stores it where the device's product reads that, else at half precision (full where the device has none).</summary>
    public static CoreTensor UploadMatrix(IComputeBackend backend, IWeightLoader weights, string name, TensorShape shape) =>
        TryUpload(backend, weights.TryGetRaw, name, shape) ?? TryUploadBf16(backend, weights, name, shape, asHalf: true)
        ?? (HalfRows(backend, weights, name, (int)shape.Dims[0], (int)shape.Dims[1]) is { } rows ? UploadHalfRows(backend, rows, (int)shape.Dims[1]) : UploadFloats(backend, weights.ReadF32(name), shape));

    /// <summary>Where each row of a half-precision matrix is in its mapped file, or null when it is stored otherwise or the device has no use for halves.</summary>
    private static nint[]? HalfRows(IComputeBackend backend, IWeightLoader weights, string name, int rows, int cols) =>
        backend.BestSgemmPrecision == SgemmPrecision.Fp16 && weights.TryGetHalf(name, out nint data, out long count) && count == (long)rows * cols
            ? [.. Enumerable.Range(0, rows).Select(row => data + (nint)row * cols * sizeof(ushort))] : null;

    /// <summary>Rows from mapped files as one half-precision matrix. Their pages are released after the copy.</summary>
    private static unsafe CoreTensor UploadHalfRows(IComputeBackend backend, nint[] rows, int cols)
    {
        var stored = backend.UploadHalf(TensorShape.D2(rows.Length, cols), (first, part) =>
        {
            for (int at = 0; at < part.Length;)
            {
                var (row, column) = Math.DivRem(first + at, cols);
                int count = (int)Math.Min(cols - column, part.Length - at);
                new ReadOnlySpan<byte>((void*)(rows[row] + (nint)column * sizeof(ushort)), count * sizeof(ushort)).CopyTo(MemoryMarshal.AsBytes(part.Slice(at, count)));
                at += count;
            }
        });
        long width = (long)cols * sizeof(ushort);
        for (int from = 0, to; from < rows.Length; from = to)
        {
            for (to = from + 1; to < rows.Length && rows[to] == rows[to - 1] + (nint)width; to++) { }
            MappedPages.Release((void*)rows[from], (to - from) * width);
        }
        return stored;
    }

    /// <summary>A weight matrix at the precision the device multiplies fastest.</summary>
    public static CoreTensor UploadFloats(IComputeBackend backend, float[] values, TensorShape shape)
    {
        switch (backend.BestSgemmPrecision)
        {
            case SgemmPrecision.Fp16:
                return UploadAsHalf(backend, values, shape);
            case SgemmPrecision.Bf16:
                return backend.UploadBf16(Array.ConvertAll(values, v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)), shape);
            default:
                return backend.Upload(values, shape, exact: true);
        }
    }

    /// <summary>Full-precision values as a half-precision tensor.</summary>
    public static CoreTensor UploadAsHalf(IComputeBackend backend, float[] values, TensorShape shape) =>
        backend.UploadHalf(shape, (first, part) => TensorPrimitives.ConvertToHalf(values.AsSpan((int)first, part.Length), part));

    /// <summary>Some rows of a matrix, in the order given, as a matrix of its own: a part of a joint product, or its values in another order.</summary>
    /// <param name="storedRows">How many rows the whole matrix has.</param>
    public static unsafe CoreTensor UploadRows(IComputeBackend backend, IWeightLoader weights, string name, int storedRows, int[] rows, int cols)
    {
        var shape = TensorShape.D2(rows.Length, cols);
        if (backend.SupportsQuantizedSgemm && cols % 256 == 0
            && weights.TryGetRaw(name, out nint data, out long bytes, out DType type, out int stored, out int width) && IsSupported(type) && width == cols)
        {
            int row = checked((int)(bytes / stored));
            var picked = new byte[checked(rows.Length * row)];
            for (int i = 0; i < rows.Length; i++) new ReadOnlySpan<byte>((byte*)data + (long)rows[i] * row, row).CopyTo(picked.AsSpan(i * row));
            int first = rows.Min();
            MappedPages.Release((byte*)data + (long)first * row, (long)(rows.Max() + 1 - first) * row);
            return backend.UploadRaw(picked, shape, type);
        }
        if (HalfRows(backend, weights, name, storedRows, cols) is { } halves) return UploadHalfRows(backend, Array.ConvertAll(rows, row => halves[row]), cols);
        var all = weights.ReadF32(name);
        var values = new float[checked(rows.Length * cols)];
        for (int i = 0; i < rows.Length; i++) all.AsSpan(rows[i] * cols, cols).CopyTo(values.AsSpan(i * cols));
        return UploadFloats(backend, values, shape);
    }

    /// <summary>BF16 matrices of a safetensors file, one below the other, as they are stored.</summary>
    /// <param name="order">The rows to take of each matrix, or null for all as they come.</param>
    /// <param name="picked">Room to put them together, kept by the caller for the next time.</param>
    public static unsafe CoreTensor UploadBf16Rows(IComputeBackend backend, SafetensorsLoader file, string[] names, int rowsEach, int cols, int[]? order, ref ushort[] picked)
    {
        int rows = order?.Length ?? rowsEach, count = checked(rows * cols);
        if (names.Length > 1 || order is not null) Array.Resize(ref picked, Math.Max(picked.Length, checked(names.Length * count)));
        for (int i = 0; i < names.Length; i++)
        {
            if (!file.TryGetMappedPointer(names[i], out byte* data, out long bytes, out string type) || type != "BF16" || bytes != (long)rowsEach * cols * sizeof(ushort))
                throw new NotSupportedException($"{names[i]} is not a BF16 matrix of {rowsEach} x {cols}.");
            var all = new ReadOnlySpan<ushort>(data, checked(rowsEach * cols));
            if (names.Length == 1 && order is null)
            {
                var whole = backend.UploadBf16(all, TensorShape.D2(rows, cols));
                MappedPages.Release(data, bytes);
                return whole;
            }
            var part = picked.AsSpan(i * count, count);
            if (order is null) all.CopyTo(part);
            else for (int r = 0; r < rows; r++) all.Slice(order[r] * cols, cols).CopyTo(part[(r * cols)..]);
            MappedPages.Release(data, bytes);
        }
        return backend.UploadBf16(picked.AsSpan(0, names.Length * count), TensorShape.D2(names.Length * rows, cols));
    }

    /// <summary>Two matrices of equal width as one, the second below the first, for products whose results are used together.</summary>
    public static unsafe CoreTensor UploadStacked(IComputeBackend backend, IWeightLoader weights, string upper, string lower, int rowsEach, int cols)
    {
        var shape = TensorShape.D2(2 * rowsEach, cols);
        if (backend.SupportsQuantizedSgemm && cols % 256 == 0
            && weights.TryGetRaw(upper, out nint a, out long bytes, out DType type, out int rows, out int width) && IsSupported(type) && (rows, width) == (rowsEach, cols)
            && weights.TryGetRaw(lower, out nint b, out long lowerBytes, out DType lowerType, out int lowerRows, out int lowerWidth)
            && (lowerType, lowerBytes, lowerRows, lowerWidth) == (type, bytes, rowsEach, cols))
        {
            var tensor = backend.UploadRaw(shape, type, checked(2 * bytes), (first, part) =>
            {
                for (int at = 0; at < part.Length;)
                {
                    long offset = first + at;
                    bool second = offset >= bytes;
                    long inMatrix = second ? offset - bytes : offset;
                    int count = (int)Math.Min(bytes - inMatrix, part.Length - at);
                    new ReadOnlySpan<byte>((byte*)(second ? b : a) + inMatrix, count).CopyTo(part.Slice(at, count));
                    at += count;
                }
            });
            MappedPages.Release((void*)a, bytes);
            MappedPages.Release((void*)b, bytes);
            return tensor;
        }
        if (HalfRows(backend, weights, upper, rowsEach, cols) is { } first && HalfRows(backend, weights, lower, rowsEach, cols) is { } second)
            return UploadHalfRows(backend, [.. first, .. second], cols);
        return UploadFloats(backend, [.. weights.ReadF32(upper), .. weights.ReadF32(lower)], shape);
    }

    private const long WorkingMemory = 2_000_000_000;

    /// <summary>Whether a transformer whose blocks have these matrices runs on the device with room for its working buffers.</summary>
    public static bool BlocksFitOn(IComputeBackend? device, IWeightLoader weights, IEnumerable<(string Name, int Rows, int Cols)> matrices, long extraBytes = 0)
    {
        if (device is not (IVisionOpsBackend and IImageOpsBackend)) return false;
        if (device is not Vulkan.VulkanBackend vulkan) return true;
        double bytes = matrices.Sum(m => weights.TryGetRaw(m.Name, out _, out long stored, out DType type, out _, out _) && IsSupported(type) ? stored : 2.0 * m.Rows * m.Cols);
        return bytes + WorkingMemory + extraBytes <= vulkan.VramBytes;
    }
}
