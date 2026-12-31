using System.IO.MemoryMappedFiles;
using System.Buffers.Binary;
using Microsoft.Win32.SafeHandles;
using System.Numerics.Tensors;

namespace OpenTail.Stingray.Core;

/// <summary>
/// Safetensors file reader supporting both single-file and multi-shard directory layouts.
///
/// Single file:  SafetensorsLoader.Open("model.safetensors")
/// Sharded dir:  SafetensorsLoader.OpenDirectory("path/to/model/")
///   — reads model.safetensors.index.json to map tensor names to shard files,
///     OR falls back to merging all model*.safetensors files in the directory.
///
/// Format per file: [u64-LE header_size] [header_size JSON bytes] [raw tensor data]
/// JSON maps tensor_name → {dtype, shape, data_offsets:[start, end]}.
/// </summary>
public sealed class SafetensorsLoader : IWeightLoader
{
    // One entry per tensor, points to its shard
    private sealed record TensorInfo(string Dtype, int[] Shape, long Start, long End, int ShardIndex, byte[]? Packing = null)
    {
        public long ElementCount
        {
            get { long n = 1; foreach (var d in Shape) n = checked(n * d); return n; }
        }
    }

    // The SafeTensors reference implementation caps JSON headers at 100 MiB. The cap prevents a
    // corrupt length field from turning inspection into a multi-gigabyte allocation attempt.
    private const int MaxHeaderBytes = 100 * 1024 * 1024;

    private readonly List<(FileStream file, long dataOffset)> _shards;
    private readonly SafeFileHandle[] _handles; // taken once: the stream's property empties its buffer, which two threads must not do together
    private readonly Dictionary<string, TensorInfo> _tensors;

    // Lazily created, one per shard, released only at Dispose. See TryGetMappedPointer.
    private readonly MemoryMappedFile?[] _maps;
    private readonly MemoryMappedViewAccessor?[] _views;
    private readonly nint[] _mapBases;
    private readonly object _mapGate = new();
    private bool _disposed;

    // Weights packed by ComfyUI's tools, filled when first asked for. Empty for every other file.
    private readonly bool _hasPacked;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, PackedMatrix> _packed = new(StringComparer.Ordinal);

    private SafetensorsLoader(List<(FileStream, long)> shards, Dictionary<string, TensorInfo> tensors)
    {
        _shards  = shards;
        _handles = [.. shards.Select(s => s.Item1.SafeFileHandle)];
        _tensors = tensors;
        _maps    = new MemoryMappedFile?[shards.Count];
        _views   = new MemoryMappedViewAccessor?[shards.Count];
        _mapBases = new nint[shards.Count];
        _hasPacked = tensors.Any(t => t.Value.Packing is not null || t.Key.EndsWith(PackedMatrix.Marker, StringComparison.Ordinal));
    }

    private bool TryGetPacked(string name, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out PackedMatrix? packed)
    {
        packed = null;
        if (!_hasPacked || !name.EndsWith(".weight", StringComparison.Ordinal) || !_tensors.TryGetValue(name, out var info)) return false;
        string marker = name[..^".weight".Length] + PackedMatrix.Marker;
        if (info.Packing is null && !_tensors.ContainsKey(marker)) return false;
        packed = _packed.GetOrAdd(name, _ => PackedMatrix.Parse(name, info.Packing ?? ReadRaw(marker, out string _), info.Dtype, info.Shape));
        return true;
    }

    /// <summary>Whether the file holds this weight as whole numbers of 4 or 8 bits (int8, W4A8 or NVFP4 of ComfyUI). <see cref="ReadF32"/> unpacks it.</summary>
    public bool IsPacked(string name) => TryGetPacked(name, out var packed) && packed.IsInteger;

    private bool IsCompanion(string name)
    {
        foreach (string ending in PackedMatrix.Companions)
        {
            if (!name.EndsWith(ending, StringComparison.Ordinal)) continue;
            string module = name[..^ending.Length];
            if (_tensors.ContainsKey(module + PackedMatrix.Marker) || _tensors.TryGetValue(module + ".weight", out var weight) && weight.Packing is not null) return true;
        }
        return false;
    }

    /// <summary>
    /// Exposes a tensor's bytes as a pointer into a memory-mapped view of its shard, valid until this
    /// loader is disposed.
    /// </summary>
    /// <remarks>
    /// <para><b>Why mapping and not the FileStream reads above.</b> The engine's tensor-source contract
    /// (<see cref="IModelTensorSource.GetTensorDataPtr"/>) requires a pointer that stays valid for the
    /// source's lifetime, because the forward pass stores it and reads it from other threads. A
    /// stream read into a managed array cannot promise that. Mapping also matches how GGUF is served,
    /// so residency stays OS-managed and nothing materialises a whole model — which is what the plan
    /// requires of a 7B/70B package.</para>
    ///
    /// <para><b>Deliberately additive.</b> The <see cref="ReadF32"/>/<see cref="ReadRaw"/> paths keep
    /// their FileStream behaviour because the diffusion pipeline depends on them; a mapping is created
    /// alongside, only for shards someone actually asks to map.</para>
    ///
    /// <para>Returns false when the tensor is unknown. Mapping failures throw, because a shard that
    /// cannot be mapped is not a condition a caller can sensibly continue from.</para>
    /// </remarks>
    public unsafe bool TryGetMappedPointer(string name, out byte* pointer, out long byteLength, out string dtype)
    {
        pointer = null; byteLength = 0; dtype = string.Empty;
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(name, out var info)) return false;

        nint basePtr = EnsureMapped(info.ShardIndex);
        var (_, dataOffset) = _shards[info.ShardIndex];
        pointer = (byte*)basePtr + dataOffset + info.Start;
        byteLength = info.End - info.Start;
        dtype = TryGetPacked(name, out var packed) ? packed.Format : info.Dtype;
        return true;
    }

    /// <inheritdoc/>
    public unsafe bool TryGetHalf(string name, out nint data, out long count)
    {
        bool half = TryGetMappedPointer(name, out byte* pointer, out long bytes, out string dtype) && dtype == "F16";
        (data, count) = half ? ((nint)pointer, bytes / sizeof(ushort)) : (0, 0);
        return half;
    }

    private nint EnsureMapped(int shardIndex)
    {
        lock (_mapGate)
        {
            if (_mapBases[shardIndex] != 0) return _mapBases[shardIndex];

            var (file, _) = _shards[shardIndex];
            var map = MemoryMappedFile.CreateFromFile(file, mapName: null, capacity: 0,
                MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: true);
            var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);

            unsafe
            {
                byte* basePtr = null;
                view.SafeMemoryMappedViewHandle.AcquirePointer(ref basePtr);
                // The view's own offset is 0 here, but AcquirePointer can hand back a pointer to the
                // start of the containing allocation granule, so the documented correction still
                // applies rather than being assumed away.
                basePtr += view.PointerOffset;
                _mapBases[shardIndex] = (nint)basePtr;
            }
            _maps[shardIndex] = map;
            _views[shardIndex] = view;
            return _mapBases[shardIndex];
        }
    }

    /// <inheritdoc/>
    public unsafe void ReleasePages()
    {
        lock (_mapGate)
            for (int i = 0; i < _mapBases.Length; i++)
                if (_mapBases[i] != 0) MappedPages.Release((void*)_mapBases[i], _shards[i].file.Length);
    }

    // ── Factory methods ───────────────────────────────────────────────────

    public static SafetensorsLoader Open(string path)
    {
        var (shard, tensors) = ParseFile(path, 0);
        return new SafetensorsLoader([shard], tensors);
    }

    /// <summary>The text entries of a file's <c>__metadata__</c> header; empty when there are none. Reads the header only.</summary>
    public static IReadOnlyDictionary<string, string> ReadMetadata(string path)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 65536, useAsync: false);
        if (file.Length < sizeof(ulong))
            throw new InvalidDataException($"Safetensors file '{path}' is shorter than its header length field.");
        Span<byte> hdrLenBuf = stackalloc byte[sizeof(ulong)];
        file.ReadExactly(hdrLenBuf);
        ulong hdrLen = BinaryPrimitives.ReadUInt64LittleEndian(hdrLenBuf);
        if (hdrLen > MaxHeaderBytes || hdrLen > (ulong)(file.Length - sizeof(ulong)))
            throw new InvalidDataException($"Safetensors header length {hdrLen} is invalid for '{path}'.");
        var hdrBytes = new byte[(int)hdrLen];
        file.ReadExactly(hdrBytes);

        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        using var doc = JsonDocument.Parse(hdrBytes);
        if (doc.RootElement.ValueKind == JsonValueKind.Object
            && doc.RootElement.TryGetProperty("__metadata__", out var meta) && meta.ValueKind == JsonValueKind.Object)
            foreach (var prop in meta.EnumerateObject())
                if (prop.Value.ValueKind == JsonValueKind.String) result[prop.Name] = prop.Value.GetString()!;
        return result;
    }

    /// <summary>
    /// Load a multi-shard model directory.
    /// Reads model.safetensors.index.json if present; otherwise merges all model*.safetensors files.
    /// </summary>
    public static SafetensorsLoader OpenDirectory(string dir)
    {
        string indexPath = Path.Combine(dir, "model.safetensors.index.json");
        if (File.Exists(indexPath))
            return OpenFromIndex(dir, indexPath);

        // Fallback: merge all model*.safetensors (or diffusion_pytorch_model*.safetensors) in directory
        string[] candidates = [
            ..Directory.GetFiles(dir, "model*.safetensors"),
            ..Directory.GetFiles(dir, "diffusion_pytorch_model*.safetensors"),
        ];
        Array.Sort(candidates, StringComparer.Ordinal);

        if (candidates.Length == 0)
            throw new FileNotFoundException($"No safetensors files found in directory: {dir}");

        var shards  = new List<(FileStream, long)>(candidates.Length);
        var tensors = new Dictionary<string, TensorInfo>(StringComparer.Ordinal);

        try
        {
            for (int i = 0; i < candidates.Length; i++)
            {
                var (shard, shardTensors) = ParseFile(candidates[i], i);
                try
                {
                    AddTensors(tensors, shardTensors, candidates[i]);
                    shards.Add(shard);
                }
                catch
                {
                    shard.file.Dispose();
                    throw;
                }
            }
            return new SafetensorsLoader(shards, tensors);
        }
        catch
        {
            foreach (var (file, _) in shards) file.Dispose();
            throw;
        }
    }

    private static SafetensorsLoader OpenFromIndex(string dir, string indexPath)
    {
        var indexJson = File.ReadAllBytes(indexPath);
        using var doc = JsonDocument.Parse(indexJson);
        if (doc.RootElement.ValueKind != JsonValueKind.Object
            || !doc.RootElement.TryGetProperty("weight_map", out var weightMap)
            || weightMap.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Safetensors shard index must contain a weight_map object.");

        // Collect unique shard filenames in sorted order
        var shardFileNames = new SortedSet<string>(StringComparer.Ordinal);
        var expectedShardByTensor = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var prop in weightMap.EnumerateObject())
        {
            if (prop.Value.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(prop.Value.GetString()))
                throw new InvalidDataException($"Safetensors shard index has no shard filename for tensor '{prop.Name}'.");
            if (!expectedShardByTensor.TryAdd(prop.Name, prop.Value.GetString()!))
                throw new InvalidDataException($"Safetensors shard index contains duplicate tensor '{prop.Name}'.");
            shardFileNames.Add(prop.Value.GetString()!);
        }

        string root = Path.GetFullPath(dir);
        string rootPrefix = Path.EndsInDirectorySeparator(root) ? root : root + Path.DirectorySeparatorChar;

        var shards  = new List<(FileStream, long)>(shardFileNames.Count);
        var tensors = new Dictionary<string, TensorInfo>(StringComparer.Ordinal);
        var shardIndexByName = new Dictionary<string, int>(StringComparer.Ordinal);

        try
        {
            foreach (var shardFile in shardFileNames)
            {
                int idx = shards.Count;
                string shardPath = Path.GetFullPath(Path.Combine(root, shardFile));
                if (!shardPath.StartsWith(rootPrefix, StringComparison.Ordinal))
                    throw new InvalidDataException($"Safetensors shard index references '{shardFile}' outside package root.");
                var (shard, shardTensors) = ParseFile(shardPath, idx);
                try
                {
                    AddTensors(tensors, shardTensors, shardPath);
                    shards.Add(shard);
                    shardIndexByName.Add(shardFile, idx);
                }
                catch
                {
                    shard.file.Dispose();
                    throw;
                }
            }

            if (tensors.Count != expectedShardByTensor.Count)
                throw new InvalidDataException("Safetensors shard index and shard tensor inventories differ.");
            foreach (var (tensorName, shardName) in expectedShardByTensor)
            {
                if (!tensors.TryGetValue(tensorName, out var tensor)
                    || tensor.ShardIndex != shardIndexByName[shardName])
                    throw new InvalidDataException($"Safetensors shard index maps tensor '{tensorName}' to the wrong shard.");
            }
            return new SafetensorsLoader(shards, tensors);
        }
        catch
        {
            foreach (var (file, _) in shards) file.Dispose();
            throw;
        }
    }

    // ── Tensor access ─────────────────────────────────────────────────────

    public bool Contains(string name) => _tensors.ContainsKey(name);

    /// <summary>
    /// Makes the tensor <paramref name="name"/> also answer to <paramref name="alias"/>: the same data, with no copy, for a file whose names are
    /// another naming of the model's (Hugging Face names for Wan's UMT5, for one). Does nothing if <paramref name="alias"/> already exists or
    /// <paramref name="name"/> is not in the file.
    /// </summary>
    public void AddAlias(string alias, string name)
    {
        if (!_tensors.ContainsKey(alias) && _tensors.TryGetValue(name, out var info)) _tensors[alias] = info;
    }

    /// <summary>The names of the tensors, without those that only serve to unpack a weight beside them.</summary>
    public IEnumerable<string> TensorNames => _hasPacked ? _tensors.Keys.Where(name => !IsCompanion(name)) : _tensors.Keys;

    /// <summary>Number of tensors across all opened shards.</summary>
    public int TensorCount => _tensors.Count;

    /// <summary>Returns the storage dtype declared for a tensor without reading its data; for a packed weight the name of the packing, such as "nvfp4".</summary>
    public string GetDtype(string name)
    {
        if (!_tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Safetensors tensor not found: '{name}'");
        return TryGetPacked(name, out var packed) ? packed.Format : info.Dtype;
    }

    // STINGRAY_PROFILE_WEIGHT_READ=1 splits reading weights into waiting for the file and converting the numbers (docs/068 Stage A1).
    private static readonly bool s_profWeightRead = Environment.GetEnvironmentVariable("STINGRAY_PROFILE_WEIGHT_READ") == "1";
    private static long s_profClockTicks, s_profDiskTicks, s_profConvertTicks, s_profReadCount, s_profBytesRead, s_profFloatsProduced;

    /// <summary>Prints the accumulated weight-read profile if <c>STINGRAY_PROFILE_WEIGHT_READ=1</c> is set; a no-op otherwise. "disk" and "convert" are the time of all threads together, "total" is the
    /// clock's. Cumulative over every <see cref="SafetensorsLoader"/> in the process (matches this codebase's other <c>STINGRAY_PROFILE_*</c> counters).</summary>
    public static void PrintWeightReadProfile(string label)
    {
        if (!s_profWeightRead) return;
        double ms = 1000.0 / System.Diagnostics.Stopwatch.Frequency, totalMs = s_profClockTicks * ms, gb = s_profBytesRead / (1024.0 * 1024.0 * 1024.0);
        Console.Error.WriteLine(
            $"[WeightRead:{label}] reads={s_profReadCount} bytes={gb:F3}GB floats={s_profFloatsProduced:N0} " +
            $"disk={s_profDiskTicks * ms:F1}ms convert={s_profConvertTicks * ms:F1}ms total={totalMs:F1}ms " +
            $"({(totalMs > 0 ? gb / (totalMs / 1000.0) : 0):F2}GB/s, {(totalMs > 0 ? s_profFloatsProduced / (totalMs / 1000.0) / 1e6 : 0):F1}M floats/s)");
    }

    /// <summary>Read a tensor as float32. Handles F32, F16, BF16, F8_E4M3, F8_E5M2, and weights packed by ComfyUI's tools.</summary>
    public float[] ReadF32(string name) => TryGetPacked(name, out var packed)
        ? packed.Unpack(name, () => ReadRaw(name, out _), ending => ReadStored(name + ending))
        : ReadStored(name);

    /// <summary>What becomes of one row of a matrix.</summary>
    public delegate void RowReader(int row, ReadOnlySpan<float> values);

    /// <summary>Gives a matrix to <paramref name="read"/> row by row, from several threads, for a caller that makes something smaller of it: the whole of it is never in memory as float32.</summary>
    public void ReadRows(string name, int columns, RowReader read)
    {
        if (!_tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Safetensors tensor not found: '{name}'");
        int elements = checked((int)info.ElementCount);
        if (elements % columns != 0) throw new ArgumentException($"'{name}' has {elements} values, which are not rows of {columns}.", nameof(columns));
        ToFloats? convert = TryGetPacked(name, out _) ? null : info.Dtype switch
        {
            "F32" => (stored, to) => MemoryMarshal.Cast<byte, float>(stored).CopyTo(to),
            "F16" => (stored, to) => TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<byte, Half>(stored), to),
            "BF16" => FastVectorTypeConverter.ConvertBf16ToF32,
            _ => null,
        };
        if (convert is null)
        {
            var whole = ReadF32(name);
            Parallel.For(0, elements / columns, r => read(r, whole.AsSpan(r * columns, columns)));
            return;
        }
        FileParts.Read(_handles[info.ShardIndex], _shards[info.ShardIndex].dataOffset + info.Start, elements, BytesPerElement(info.Dtype), (stored, first, count) =>
        {
            float[] rows = System.Buffers.ArrayPool<float>.Shared.Rent(count);
            try
            {
                convert(stored, rows.AsSpan(0, count));
                for (int at = 0; at < count; at += columns) read((first + at) / columns, rows.AsSpan(at, columns));
            }
            finally { System.Buffers.ArrayPool<float>.Shared.Return(rows); }
        }, columns);
    }

    private float[] ReadStored(string name)
    {
        if (!_tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Safetensors tensor not found: '{name}'");
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        var file = _handles[info.ShardIndex];
        long offset = _shards[info.ShardIndex].dataOffset + info.Start;
        var result = GC.AllocateUninitializedArray<float>(checked((int)info.ElementCount));

        // E4M3FN and E5M2 have non-finite encodings (0x7F is NaN in the first, exponent 31 is Inf or NaN in the second), which the tables behind these two converters know.
        switch (info.Dtype)
        {
            case "F32": FileParts.Fill(file, offset, result); break;
            case "F16": Convert(2, (stored, to) => TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<byte, Half>(stored), to)); break;
            case "BF16": Convert(2, FastVectorTypeConverter.ConvertBf16ToF32); break;
            case "F8_E4M3": Convert(1, FastVectorTypeConverter.ConvertFp8E4M3ToF32); break;
            case "F8_E5M2": Convert(1, FastVectorTypeConverter.ConvertFp8E5M2ToF32); break;
            default: throw new NotSupportedException($"Safetensors dtype '{info.Dtype}' not supported.");
        }

        if (s_profWeightRead)
        {
            long clock = System.Diagnostics.Stopwatch.GetTimestamp() - started;
            Interlocked.Add(ref s_profClockTicks, clock);
            if (info.Dtype == "F32") Interlocked.Add(ref s_profDiskTicks, clock);
            Interlocked.Increment(ref s_profReadCount);
            Interlocked.Add(ref s_profBytesRead, info.End - info.Start);
            Interlocked.Add(ref s_profFloatsProduced, result.Length);
        }
        return result;

        void Convert(int size, ToFloats convert)
        {
            long mark = 0;
            FileParts.Read(file, offset, result.Length, size, (stored, first, count) =>
            {
                long at = s_profWeightRead ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                convert(stored, result.AsSpan(first, count));
                if (s_profWeightRead) Interlocked.Add(ref mark, System.Diagnostics.Stopwatch.GetTimestamp() - at);
            });
            Interlocked.Add(ref s_profConvertTicks, mark);
        }
    }

    private delegate void ToFloats(ReadOnlySpan<byte> stored, Span<float> to);

    /// <summary>
    /// Read a tensor's raw (unconverted) bytes plus its safetensors dtype string
    /// (e.g. "BF16", "F32"). For consumers that keep large tensors in their storage
    /// dtype and convert rows on demand (e.g. the DSpark draft head's BF16
    /// embedding/markov tables) instead of materializing a full F32 copy.
    /// </summary>
    public byte[] ReadRaw(string name, out string dtype)
    {
        if (!_tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Safetensors tensor not found: '{name}'");

        long byteLen = info.End - info.Start;
        var raw = GC.AllocateUninitializedArray<byte>(checked((int)byteLen));
        FileParts.Fill(_handles[info.ShardIndex], _shards[info.ShardIndex].dataOffset + info.Start, raw);
        dtype = info.Dtype;
        return raw;
    }

    /// <summary>Read tensor shape without loading data. For a packed weight: its shape once unpacked.</summary>
    public int[] GetShape(string name)
    {
        if (!_tensors.TryGetValue(name, out var info))
            throw new KeyNotFoundException($"Safetensors tensor not found: '{name}'");
        return (int[])(TryGetPacked(name, out var packed) ? packed.Shape : info.Shape).Clone();
    }

    // ── Internal parsing ──────────────────────────────────────────────────

    private static ((FileStream file, long dataOffset), Dictionary<string, TensorInfo>) ParseFile(string path, int shardIdx)
    {
        var file = FileParts.Open(path);
        try
        {
            if (file.Length < sizeof(ulong))
                throw new InvalidDataException($"Safetensors file '{path}' is shorter than its header length field.");

            Span<byte> hdrLenBuf = stackalloc byte[sizeof(ulong)];
            file.ReadExactly(hdrLenBuf);
            ulong hdrLen = BinaryPrimitives.ReadUInt64LittleEndian(hdrLenBuf);
            long maxAvailableHeader = file.Length - sizeof(ulong);
            if (hdrLen > MaxHeaderBytes || hdrLen > (ulong)maxAvailableHeader)
                throw new InvalidDataException($"Safetensors header length {hdrLen} is invalid for '{path}'.");

            var hdrBytes = new byte[(int)hdrLen];
            file.ReadExactly(hdrBytes);
            long dataOffset = 8L + (long)hdrLen;
            long dataLength = file.Length - dataOffset;

            var tensors = new Dictionary<string, TensorInfo>(StringComparer.Ordinal);
            using var doc = JsonDocument.Parse(hdrBytes);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException("Safetensors header root must be a JSON object.");
            var ranges = new List<(long Start, long End, string Name)>();
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (prop.Name == "__metadata__") continue;
                var obj      = prop.Value;
                if (obj.ValueKind != JsonValueKind.Object)
                    throw new InvalidDataException($"Safetensors tensor '{prop.Name}' descriptor must be an object.");
                var dtype    = obj.GetProperty("dtype").GetString();
                if (string.IsNullOrEmpty(dtype))
                    throw new InvalidDataException($"Safetensors tensor '{prop.Name}' has no dtype.");
                var shapeArr = obj.GetProperty("shape");
                var offsets  = obj.GetProperty("data_offsets");
                if (shapeArr.ValueKind != JsonValueKind.Array || offsets.ValueKind != JsonValueKind.Array
                    || offsets.GetArrayLength() != 2)
                    throw new InvalidDataException($"Safetensors tensor '{prop.Name}' has an invalid shape or data_offsets descriptor.");

                int[] shape = new int[shapeArr.GetArrayLength()];
                int si = 0;
                foreach (var el in shapeArr.EnumerateArray())
                {
                    int dim = el.GetInt32();
                    if (dim < 0) throw new InvalidDataException($"Safetensors tensor '{prop.Name}' has a negative shape dimension.");
                    shape[si++] = dim;
                }

                long start = offsets[0].GetInt64();
                long end   = offsets[1].GetInt64();
                if (start < 0 || end < start || end > dataLength)
                    throw new InvalidDataException($"Safetensors tensor '{prop.Name}' has data offsets outside its shard.");

                var info = new TensorInfo(dtype, shape, start, end, shardIdx);
                int bytesPerElement = BytesPerElement(dtype);
                if (bytesPerElement > 0 && checked(info.ElementCount * bytesPerElement) != end - start)
                    throw new InvalidDataException($"Safetensors tensor '{prop.Name}' byte range does not match its shape and dtype.");
                if (!tensors.TryAdd(prop.Name, info))
                    throw new InvalidDataException($"Safetensors header contains duplicate tensor '{prop.Name}'.");
                ranges.Add((start, end, prop.Name));
            }

            foreach (var (module, settings) in PackedMatrix.FromHeader(doc.RootElement))
                if (tensors.TryGetValue(module + ".weight", out var weight)) tensors[module + ".weight"] = weight with { Packing = settings };

            long priorEnd = 0;
            foreach (var range in ranges.OrderBy(x => x.Start))
            {
                if (range.Start < priorEnd)
                    throw new InvalidDataException($"Safetensors tensor '{range.Name}' overlaps another tensor's byte range.");
                priorEnd = range.End;
            }

            return ((file, dataOffset), tensors);
        }
        catch (OverflowException ex)
        {
            file.Dispose();
            throw new InvalidDataException($"Safetensors tensor dimensions overflow in '{path}'.", ex);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    private static void AddTensors(Dictionary<string, TensorInfo> target,
        Dictionary<string, TensorInfo> source, string shardPath)
    {
        foreach (var (name, info) in source)
            if (!target.TryAdd(name, info))
                throw new InvalidDataException($"Safetensors tensor '{name}' appears in more than one shard (including '{shardPath}').");
    }

    private static int BytesPerElement(string dtype) => dtype switch
    {
        "F32" => 4,
        "F16" or "BF16" => 2,
        "F8_E4M3" or "F8_E5M2" or "I8" or "U8" => 1,
        _ => 0,
    };

    // F8 decoding now lives in FastVectorTypeConverter, which owns the lookup tables and the
    // non-finite encodings both of the helpers that used to live here got wrong.

    public void Dispose()
    {
        lock (_mapGate)
        {
            if (_disposed) return;
            _disposed = true;
            for (int i = 0; i < _views.Length; i++)
            {
                if (_mapBases[i] != 0) _views[i]!.SafeMemoryMappedViewHandle.ReleasePointer();
                _views[i]?.Dispose();
                _maps[i]?.Dispose();
                _mapBases[i] = 0;
            }
        }
        foreach (var (file, _) in _shards) file.Dispose();
    }

    /// <inheritdoc/>
    /// Safetensors data is plain float32 (no block quantization) and is accessed via
    /// <see cref="ReadF32"/>. Raw pointer access is not supported for this backend.
    public unsafe bool TryGetRaw(string name,
        out nint dataPtr, out long byteLen,
        out DType dtype, out int rows, out int cols)
    {
        dataPtr = 0; byteLen = 0; dtype = default; rows = 0; cols = 0;
        return false;
    }
}


