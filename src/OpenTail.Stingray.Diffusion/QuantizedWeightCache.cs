using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Cpu;

namespace OpenTail.Stingray.Diffusion;

/// <summary>A low-rank delta that can be applied after the base matrix multiply without unpacking a quantized checkpoint.</summary>
internal interface IWeightLinearDelta
{
    void AddLinearDelta(string weightName, ReadOnlySpan<float> input, Span<float> output, int rows, int inDim, int outDim);
}

/// <summary>
/// Bounded weight-repacking cache and direct quantized matmul dispatcher for diffusion models.
/// Tensors in Q4_K with compatible dimensions are repacked once into Q4Kx8 layout and cached up to
/// an explicit byte budget, routing to <see cref="SimdKernels.TryMatMulBatchedQ4Kx8"/>.
/// Uncached/incompatible tensors fall back to <see cref="SimdKernels.MatMulBatched"/> directly on
/// raw mmap bytes without allocating FP32 weight buffers. FP32 weights used with a real token batch
/// (raw FP32 tensors, or any tensor from a loader without raw access such as safetensors, via
/// <see cref="IWeightLoader.ReadF32"/>) are packed once into <see cref="PackedSgemmF32"/> panels
/// under the same byte budget; half-precision safetensors are multiplied in the mapped file instead when memory is short, and weights that a safetensors file holds in 4 or 8 bits are kept as Q8_0. Anything left over falls back to
/// <see cref="IWeightLoader.ReadF32"/> + <see cref="DiffusionOps.Linear"/>.
/// </summary>
public sealed class QuantizedWeightCache : IDisposable
{
    private readonly IWeightLoader _weights;
    private readonly string _prefix;
    private readonly long _budgetBytes;
    private readonly bool _halvesStayInFile;
    private long _usedBytes;
    private readonly Dictionary<string, nint> _quantized = new(StringComparer.Ordinal);
    private readonly Dictionary<string, nint> _packedF32 = new(StringComparer.Ordinal);
    private bool _disposed;

    public long BudgetBytes => _budgetBytes;
    public long UsedBytes => _usedBytes;
    public int CachedTensorCount
    {
        get
        {
            lock (_quantized) return _quantized.Count + _packedF32.Count;
        }
    }

    /// <param name="halvesStayInFile">
    /// Half-precision matrices of a safetensors file are always multiplied where the file is mapped, also when there is room for an unpacked copy.
    /// For models whose products have hundreds of rows, where that is no slower.
    /// </param>
    public QuantizedWeightCache(IWeightLoader weights, string prefix = "", long? budgetBytes = null, bool halvesStayInFile = false)
    {
        _halvesStayInFile = halvesStayInFile;
        _weights = weights ?? throw new ArgumentNullException(nameof(weights));
        _prefix = prefix;
        _budgetBytes = budgetBytes ?? ResolveBudget();
    }

    private static long ResolveBudget()
    {
        string? raw = Environment.GetEnvironmentVariable("STINGRAY_Q4KX8_CACHE_MB");
        if (long.TryParse(raw, out long mb)) return mb > 0 ? mb * 1024 * 1024 : 0;
        long available = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        return available > 0 ? available / 3 : 0;
    }

    private string Resolve(string name) => _prefix.Length == 0 ? name : _prefix + name;

    public float[] Linear(string weightName, ReadOnlySpan<float> x, ReadOnlySpan<float> bias, int n, int inDim, int outDim, bool allowQ8 = false)
    {
        var result = new float[n * outDim];
        Linear(weightName, x, bias, result.AsSpan(), n, inDim, outDim, allowQ8);
        return result;
    }

    /// <param name="allowQ8">
    /// True lets a quantized weight be multiplied with inputs rounded to 8 bits (the repacked Q4_K kernel and <see cref="SimdKernels.MatMulBatched"/>'s own fast path), which is quicker and good
    /// enough for a language model's next word. It is not for pictures: with a wide range of values, as in a time step's modulation, one step moved by 6 to 9% in FLUX.1, Wan 2.2 and the first
    /// Qwen-Image (measured on 2026-12-24 and 2026-12-25). So exact is the default, and only a model that was looked at and timed asks for the other.
    /// </param>
    public unsafe void Linear(string weightName, ReadOnlySpan<float> x, ReadOnlySpan<float> bias, Span<float> output, int n, int inDim, int outDim, bool allowQ8 = false)
    {
        string resolved = Resolve(weightName);

        bool compact = false;
        if (_weights.TryGetRaw(resolved, out nint dataPtr, out _, out DType dtype, out int rows, out int cols)
            || (compact = TryGetCompact(resolved, outDim, inDim, out dataPtr, out dtype, out rows, out cols)))
        {
            if (rows == outDim && cols == inDim)
            {
                fixed (float* px = x, po = output)
                {
                    // 1. Try repacked Q4_K_X8 kernel (fastest path) -- also int8-activation-
                    // quantized internally (QuantizeRowToQ8KS), so gated on allowQ8 too.
                    if (allowQ8 && dtype == DType.Q4_K && SimdKernels.CanRepackQ4Kx8(rows, cols))
                    {
                        byte* packed = GetOrCreateRepackedQ4Kx8(resolved, (byte*)dataPtr, rows, cols);
                        if (packed != null && SimdKernels.TryMatMulBatchedQ4Kx8(po, packed, px, n, rows, cols))
                        {
                            AddDeltaAndBias(weightName, x, output, bias, n, inDim, outDim);
                            return;
                        }
                    }

                    // 2. FP32 weights, or quantized weights whose caller refused the int8-activation
                    // path (allowQ8: false, e.g. SD3.5), with a real token batch: panel-packed 6x16
                    // SGEMM (1.5-2x the dot-product kernel on DiT shapes, see PackedSgemmF32).
                    // Quantized weights are dequantized once via ReadF32 -- the alternative for them
                    // is re-dequantizing every weight row for every group of 4 tokens.
                    if ((dtype == DType.Float32 || !allowQ8 && !compact) && n >= MinBatchForPackedF32 && PackedSgemmF32.IsSupported)
                    {
                        float* packedF32 = dtype == DType.Float32
                            ? GetOrCreatePackedF32(resolved, (float*)dataPtr, rows, cols)
                            : GetOrCreatePackedF32(resolved, rows, cols);
                        if (packedF32 != null)
                        {
                            PackedSgemmF32.Gemm(po, px, packedF32, null, n, rows, cols);
                            AddDeltaAndBias(weightName, x, output, bias, n, inDim, outDim);
                            return;
                        }
                    }

                    // 3. Block-quantized, F16 and BF16 weights with a real token batch that were not cached above:
                    // dequantize-on-the-fly packed GEMM. Measured on real diffusion tensors (Qwen
                    // Image Q3_K/Q4_K at m=271, Wan2.2 Q5_K at m=1024): 1.1-4x faster than
                    // MatMulBatched, and exact (FP32 activations), where MatMulBatched's int8 paths
                    // carried relErr ~4e-3.
                    if (PackedProductPays(dtype, n, cols))
                    {
                        PackedSgemmF32.GemmQuant(po, px, (byte*)dataPtr, dtype, n, rows, cols);
                        AddDeltaAndBias(weightName, x, output, bias, n, inDim, outDim);
                        return;
                    }

                    // 4. Direct raw-quantized MatMulBatched (small batches: fused MatVec)
                    SimdKernels.MatMulBatched(po, (byte*)dataPtr, px, n, rows, cols, dtype, allowQ8: allowQ8, floatActivations: !allowQ8, allowBlas: true);
                    AddDeltaAndBias(weightName, x, output, bias, n, inDim, outDim);
                    return;
                }
            }
        }

        // 5. Loaders without raw access (SafetensorsLoader.TryGetRaw always declines): pack the
        // ReadF32 result once and keep it. Without this every call re-read (copied) the whole
        // weight tensor and ran the dot-product kernel -- ~95% of Wan's CPU DiT time.
        // F16 and BF16 files can also be multiplied where they are mapped, which gives the same bits and takes no memory of its own.
        // That is the choice when the model asks for it, when the copy would crowd the PC, and for a few rows, where the other way is
        // to unpack the whole matrix first. FLUX.2 Klein at 512x512 (512 to 1536 rows): 98 s against 104 and 111 s with copies (2026-12-24).
        bool inPlace = TryGetMappedHalf(resolved, outDim, inDim, out byte* mapped, out DType half) && PackedSgemmF32.CanGemmStreaming(half, inDim);
        if (n >= MinBatchForPackedF32 && PackedSgemmF32.IsSupported && !(inPlace && _halvesStayInFile))
        {
            float* packedF32 = GetOrCreatePackedF32(resolved, outDim, inDim, onlyWithRoom: inPlace);
            if (packedF32 != null)
            {
                fixed (float* px = x, po = output)
                    PackedSgemmF32.Gemm(po, px, packedF32, null, n, outDim, inDim);
                ApplyBias(output, bias, n, outDim);
                return;
            }
        }

        if (inPlace)
        {
            fixed (float* px = x, po = output)
                PackedSgemmF32.GemmQuant(po, px, mapped, half, n, outDim, inDim);
            ApplyBias(output, bias, n, outDim);
            return;
        }

        // 6. Fallback: ReadF32 + DiffusionOps.Linear
        float[] w = _weights.ReadF32(resolved);
        DiffusionOps.Linear(x, w, bias, output, n, inDim, outDim);
    }

    private void AddDeltaAndBias(string weightName, ReadOnlySpan<float> input, Span<float> output, ReadOnlySpan<float> bias, int rows, int inDim, int outDim)
    {
        if (_weights is IWeightLinearDelta delta)
            delta.AddLinearDelta(Resolve(weightName), input, output, rows, inDim, outDim);
        ApplyBias(output, bias, rows, outDim);
    }

    /// <summary>
    /// A matrix that its safetensors file holds in 4 or 8 bits, unpacked once and kept as Q8_0: a quarter of the memory of 32-bit numbers, and every
    /// product for GGUF files takes it. False when the file or the budget has no such thing.
    /// </summary>
    private unsafe bool TryGetCompact(string name, int outDim, int inDim, out nint data, out DType dtype, out int rows, out int cols)
    {
        (data, dtype, rows, cols) = (0, DType.Q8_0, outDim, inDim);
        if (inDim % 32 != 0 || _weights is not SafetensorsLoader file || !file.Contains(name) || !file.IsPacked(name)
            || !file.GetShape(name).AsSpan().SequenceEqual([outDim, inDim])) return false;
        lock (_quantized)
        {
            if (_quantized.TryGetValue(name, out data)) return true;
            int rowBytes = inDim / 32 * 34;
            long bytes = (long)outDim * rowBytes;
            if (_usedBytes + bytes > _budgetBytes) return false;

            float[] weights = file.ReadF32(name);
            var blocks = (byte*)NativeMemory.Alloc((nuint)bytes);
            Parallel.For(0, outDim, r => FastVectorTypeConverter.ConvertF32ToQ8_0(weights.AsSpan(r * inDim, inDim), new Span<byte>(blocks + (long)r * rowBytes, rowBytes)));
            _quantized[name] = data = (nint)blocks;
            _usedBytes += bytes;
            return true;
        }
    }

    /// <summary>A half-precision matrix [rows, cols] of a safetensors file, where the file is mapped.</summary>
    private unsafe bool TryGetMappedHalf(string name, int rows, int cols, out byte* data, out DType dtype)
    {
        data = null;
        dtype = default;
        if (_weights is not SafetensorsLoader file || !file.Contains(name) || file.GetDtype(name) is not ("F16" or "BF16")
            || !file.GetShape(name).AsSpan().SequenceEqual([rows, cols])) return false;
        dtype = file.GetDtype(name) == "F16" ? DType.Float16 : DType.BFloat16;
        return file.TryGetMappedPointer(name, out data, out _, out _);
    }

    /// <summary>Whether an eighth of the PC's memory stays free after taking this much, by the garbage collector's last look at it.</summary>
    private static bool HasRoomFor(long bytes)
    {
        var memory = GC.GetGCMemoryInfo();
        return memory.TotalAvailableMemoryBytes - memory.MemoryLoadBytes - bytes > memory.TotalAvailableMemoryBytes / 8;
    }

    private unsafe float* GetOrCreatePackedF32(string name, int rows, int cols, bool onlyWithRoom = false)
    {
        lock (_quantized)
        {
            if (_packedF32.TryGetValue(name, out var cached))
                return (float*)cached;
            // Over budget: decline before reading, so the caller's fallback is the only ReadF32.
            long bytes = PackedSgemmF32.PackedFloats(rows, cols) * sizeof(float);
            if (_usedBytes + bytes > _budgetBytes || onlyWithRoom && !HasRoomFor(bytes))
                return null;
        }
        float[] w = _weights.ReadF32(name);
        if (w.Length != (long)rows * cols) return null;
        fixed (float* pw = w)
            return GetOrCreatePackedF32(name, pw, rows, cols);
    }

    private static void ApplyBias(Span<float> output, ReadOnlySpan<float> bias, int n, int outDim)
    {
        if (bias.IsEmpty) return;
        for (int t = 0; t < n; t++)
        {
            var row = output.Slice(t * outDim, outDim);
            TensorPrimitives.Add(row, bias, row);
        }
    }

    /// <summary>Below this many tokens the dot-product kernel's cost is dominated by the weight
    /// stream either way, and packing buys nothing.</summary>
    private const int MinBatchForPackedF32 = 16;

    /// <summary>
    /// Whether <see cref="PackedSgemmF32.GemmQuant"/> takes these weights and is the faster product for <paramref name="n"/> tokens. It unpacks
    /// every weight once per call, a fixed cost that enough rows repay. Measured 2026-12-23 on real tensors against MatMulBatched: Q5_K and
    /// F16 win from 8 rows (3 to 13 times), Q8_0, Q4_0, Q4_K and BF16 from about 32, Q2_K from 64 to 128. Q3_K: 128 (2026-09-24).
    /// </summary>
    internal static bool PackedProductPays(DType dtype, int n, int cols)
    {
        int least = dtype switch { DType.Q5_K or DType.Float16 => 8, DType.Q2_K or DType.Q3_K => 128, _ => 32 };
        return n >= least && PackedSgemmF32.CanGemmStreaming(dtype, cols);
    }

    private unsafe float* GetOrCreatePackedF32(string name, float* src, int rows, int cols)
    {
        lock (_quantized) // one lock for both caches: they share _usedBytes
        {
            if (_packedF32.TryGetValue(name, out var cached))
                return (float*)cached;

            long bytes = PackedSgemmF32.PackedFloats(rows, cols) * sizeof(float);
            if (_usedBytes + bytes > _budgetBytes)
                return null;

            float* buf = PackedSgemmF32.PackWeights(src, rows, cols);
            ReleaseSource(name);
            _packedF32[name] = (nint)buf;
            _usedBytes += bytes;
            return buf;
        }
    }

    private unsafe byte* GetOrCreateRepackedQ4Kx8(string name, byte* src, int rows, int cols)
    {
        lock (_quantized)
        {
            if (_quantized.TryGetValue(name, out var cached))
                return (byte*)cached;

            long bytes = SimdKernels.Q4Kx8PackedBytes(rows, cols);
            if (bytes <= 0 || _usedBytes + bytes > _budgetBytes)
                return null;

            var buf = (byte*)NativeMemory.Alloc((nuint)bytes);
            try
            {
                SimdKernels.RepackQ4KMatrix(src, buf, rows, cols);
            }
            catch
            {
                NativeMemory.Free(buf);
                throw;
            }

            ReleaseSource(name);
            _quantized[name] = (nint)buf;
            _usedBytes += bytes;
            return buf;
        }
    }

    /// <summary>The packed copy is read from now on: the file's own pages need not stay in memory beside it.</summary>
    private unsafe void ReleaseSource(string name)
    {
        if (_weights.TryGetRaw(name, out nint data, out long bytes, out _, out _, out _)) MappedPages.Release((void*)data, bytes);
    }

    public unsafe void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        lock (_quantized)
        {
            foreach (var ptr in _quantized.Values)
            {
                if (ptr != 0) NativeMemory.Free((void*)ptr);
            }
            _quantized.Clear();
            foreach (var ptr in _packedF32.Values)
            {
                if (ptr != 0) NativeMemory.AlignedFree((void*)ptr);
            }
            _packedF32.Clear();
            _usedBytes = 0;
        }
        GC.SuppressFinalize(this);
    }

    ~QuantizedWeightCache() => Dispose();
}
