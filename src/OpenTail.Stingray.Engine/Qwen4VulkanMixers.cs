using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Engine;

/// <summary>Bounded device cache for Qwen4 single-token projection matrices.</summary>
internal sealed unsafe class Qwen4VulkanMixers(VulkanBackend gpu, long capacityBytes, bool shareProjectionScratch = false,
    string profileName = "mixers", bool reuseRoutedUploads = false) : IDisposable
{
    private readonly Dictionary<(nint Ptr, int Rows, int Cols, DType Type),
        LinkedListNode<((nint, int, int, DType) Key, Qwen4VulkanProjection Projection, long Bytes)>> _entries = [];
    private readonly LinkedList<((nint, int, int, DType) Key, Qwen4VulkanProjection Projection, long Bytes)> _lru = new();
    private readonly Lock _gate = new();
    private long _bytes;
    private long _hits, _misses, _evictions, _uploadedBytes, _setupTicks;
    private long _routedAllocations, _routedReloads, _routedHits, _routedCacheHits, _routedUploadedBytes, _routedSetupTicks, _routedResidentBytes;
    private long _routedSingle, _routedTwoToFour, _routedFiveToSixteen, _routedOverTile, _routedSingleWeightBytes;
    internal (long Single, long TwoToFour, long FiveToSixteen, long OverTile, long SingleWeightBytes) RoutedGroupStats
    {
        get { lock (_gate) return (_routedSingle, _routedTwoToFour, _routedFiveToSixteen, _routedOverTile, _routedSingleWeightBytes); }
    }
    private (nint Gate, nint Up, nint Down)? _routedKey;
    private RoutedWeights? _routedWeights;
    internal (long Allocations, long Reloads, long UploadedBytes, long Hits, long ResidentBytes, long CacheHits) RoutedUploadStats
    {
        get { lock (_gate) return (_routedAllocations, _routedReloads, _routedUploadedBytes, _routedHits, _routedResidentBytes, _routedCacheHits); }
    }

    private sealed class RoutedWeights(Qwen4VulkanProjection gate, Qwen4VulkanProjection up,
        Qwen4VulkanProjection down) : IDisposable
    {
        public Qwen4VulkanProjection Gate { get; } = gate;
        public Qwen4VulkanProjection Up { get; } = up;
        public Qwen4VulkanProjection Down { get; } = down;
        public void Dispose() { Down.Dispose(); Up.Dispose(); Gate.Dispose(); }
    }

    // Routed prefill visits many short-lived expert slices. Keep one upload slot outside
    // the LRU so those slices cannot evict the shared and mixer projections.
    private (Qwen4VulkanProjection Gate, Qwen4VulkanProjection Up, Qwen4VulkanProjection Down) GetRoutedWeights(
        Qwen4ExpTensorRef gate, Qwen4ExpTensorRef up, Qwen4ExpTensorRef down, int cols, int hidden)
    {
        if (!reuseRoutedUploads)
            return (GetOrCreate(gate, cols, hidden), GetOrCreate(up, cols, hidden), GetOrCreate(down, hidden, cols));
        // Model tensor storage is immutable for the lifetime of this cache.
        var key = ((nint)gate.DataPtr, (nint)up.DataPtr, (nint)down.DataPtr);
        if (_routedWeights is { } current && _routedKey == key
            && current.Gate.CanReload(gate) && current.Up.CanReload(up) && current.Down.CanReload(down))
        {
            _routedHits++;
            return (current.Gate, current.Up, current.Down);
        }
        // Reuse an already resident complete expert without disturbing the LRU.
        // Partial hits use the scratch slot so filling the cache cannot evict a projection in use.
        if (_entries.ContainsKey((key.Item1, hidden, cols, gate.DType))
            && _entries.ContainsKey((key.Item2, hidden, cols, up.DType))
            && _entries.ContainsKey((key.Item3, cols, hidden, down.DType)))
        {
            _routedCacheHits++;
            return (GetOrCreate(gate, cols, hidden), GetOrCreate(up, cols, hidden), GetOrCreate(down, hidden, cols));
        }
        long started = ProfileEnabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        _routedKey = null;
        if (_routedWeights is { } slot && slot.Gate.CanReload(gate) && slot.Up.CanReload(up) && slot.Down.CanReload(down))
        {
            try { slot.Gate.Reload(gate); slot.Up.Reload(up); slot.Down.Reload(down); }
            catch { slot.Dispose(); _routedWeights = null; _routedResidentBytes = 0; throw; }
            _routedReloads++;
        }
        else
        {
            _routedWeights?.Dispose();
            _routedWeights = null;
            _routedResidentBytes = 0;
            var g = new Qwen4VulkanProjection(gpu, gate, _scratch);
            Qwen4VulkanProjection? u = null;
            try
            {
                u = new Qwen4VulkanProjection(gpu, up, _scratch);
                _routedWeights = new(g, u, new Qwen4VulkanProjection(gpu, down, _scratch));
            }
            catch { u?.Dispose(); g.Dispose(); throw; }
            _routedAllocations++;
            _routedResidentBytes = gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize;
        }
        _routedUploadedBytes += gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize;
        _routedKey = key;
        if (ProfileEnabled) _routedSetupTicks += System.Diagnostics.Stopwatch.GetTimestamp() - started;
        return (_routedWeights.Gate, _routedWeights.Up, _routedWeights.Down);
    }
    private static readonly bool ProfileEnabled = Environment.GetEnvironmentVariable("STINGRAY_Q4E_PROFILE") == "1";
    internal (long Hits, long Misses, long Evictions, long UploadedBytes, long ResidentBytes) CacheStats
    {
        get { lock (_gate) return (_hits, _misses, _evictions, _uploadedBytes, _bytes); }
    }

    internal void WriteProfile(TextWriter writer)
    {
        lock (_gate) WriteProfileLocked(writer);
    }

    private void WriteProfileLocked(TextWriter writer)
    {
        double ms = System.Diagnostics.Stopwatch.GetElapsedTime(0, _setupTicks).TotalMilliseconds;
        writer.WriteLine($"[q4e-vulkan-{profileName}] hits={_hits} misses={_misses} evictions={_evictions} " +
            $"residentWeightBytes={_bytes} uploadedWeightBytes={_uploadedBytes} weightSetupMs={ms:F1} " +
            $"routedAllocations={_routedAllocations} routedReloads={_routedReloads} routedHits={_routedHits} routedUploadedBytes={_routedUploadedBytes} " +
            $"routedCacheHits={_routedCacheHits} routedResidentWeightBytes={_routedResidentBytes} totalResidentWeightBytes={_bytes + _routedResidentBytes} " +
            $"routedGroups[1/2-4/5-16/17+]={_routedSingle}/{_routedTwoToFour}/{_routedFiveToSixteen}/{_routedOverTile} " +
            $"routedSingleRequestedWeightBytes={_routedSingleWeightBytes} " +
            $"routedSetupMs={System.Diagnostics.Stopwatch.GetElapsedTime(0, _routedSetupTicks).TotalMilliseconds:F1} " +
            $"sharedProjectionScratchBytes={_scratch?.LogicalBytes ?? 0} mixerWorkspaceBytes={WorkspaceBytes} " +
            $"projectionBatches={ProjectionBatchCalls} sharedBatches={SharedBatchCalls} routedBatches={RoutedBatchCalls} " +
            $"expertProjectionTokenRows={BatchProjectedTokenRows} (workspace excludes private projection buffers, host arrays and driver overhead; setup includes allocation and upload)");
    }
    private readonly Qwen4VulkanProjectionScratch? _scratch = shareProjectionScratch ? new(gpu) : null;
    internal int ProjectionWorkspaceCount => _scratch?.WorkspaceCount ?? 0;

    // Logical device bytes owned by the mixer, excluding weights and private projection buffers.
    private static long WorkspaceTensorBytes(Tensor? tensor) =>
        tensor is null ? 0 : checked(tensor.ElementCount * sizeof(float));

    internal long WorkspaceBytes
    {
        get
        {
            lock (_gate)
            {
                return (_scratch?.LogicalBytes ?? 0) + (_batch?.LogicalBytes ?? 0)
                    + (_hasProjectionInput ? WorkspaceTensorBytes(_projectionInput) : 0)
                    + (_hasProjectionOutput ? WorkspaceTensorBytes(_projectionOutput) : 0)
                    + WorkspaceTensorBytes(_routePairs) + WorkspaceTensorBytes(_routeIds)
                    + WorkspaceTensorBytes(_routeWeights) + WorkspaceTensorBytes(_routeOutput);
            }
        }
    }
    private bool _disposed;
    private BatchWorkspace? _batch;
    private Tensor? _routePairs, _routeIds, _routeWeights, _routeOutput;
    private readonly int[] _routeTileIds = new int[BatchWorkspace.Tokens];
    internal int SharedBatchCalls { get; private set; }
    internal int RoutedBatchCalls { get; private set; }

    private sealed class BatchWorkspace : IDisposable
    {
        private readonly VulkanBackend _gpu;
        private readonly List<Tensor> _owned = [];
        public Tensor Input { get; }
        public Tensor Gate { get; }
        public Tensor Up { get; }
        public Tensor Output { get; }
        public float[] HostInput { get; }
        public float[] HostOutput { get; }
        public const int Tokens = 16;
        public long LogicalBytes => _owned.Sum(WorkspaceTensorBytes);

        public BatchWorkspace(VulkanBackend gpu, int cols, int hidden, int rows)
        {
            _gpu = gpu;
            Tensor Allocate(int size)
            {
                var tensor = gpu.Allocate(TensorShape.D1(size), exact: true);
                _owned.Add(tensor);
                return tensor;
            }
            try
            {
                Input = Allocate(checked(Tokens * cols));
                Gate = Allocate(checked(Tokens * hidden));
                Up = Allocate(checked(Tokens * hidden));
                Output = Allocate(checked(Tokens * rows));
                HostInput = new float[Tokens * cols];
                HostOutput = new float[Tokens * rows];
            }
            catch { Dispose(); throw; }
        }
        public void Dispose()
        {
            foreach (var tensor in _owned) _gpu.Free(tensor);
            _owned.Clear();
        }
    }

    // Release the old allocation before requesting a larger one to limit peak memory.
    // If allocation fails, the caller must retain no ownership of the freed buffer.
    internal static void ReplaceBuffer<T>(ref T? buffer, Action<T> free, Func<T> allocate) where T : class
    {
        var previous = buffer;
        buffer = null;
        if (previous is not null) free(previous);
        buffer = allocate();
    }

    private Tensor _projectionInput = null!, _projectionOutput = null!;
    private float[] _projectionHostInput = [], _projectionHostOutput = [];
    private bool _hasProjectionInput, _hasProjectionOutput;
    internal int ProjectionBatchCalls { get; private set; }

    private bool CanProjectBatch(Qwen4ExpTensorRef weight, int cols, int rows) =>
        weight.Info.Dimensions.Length == 2 && weight.Info.Dimensions[0] == cols && weight.Info.Dimensions[1] == rows
        && (weight.DType is DType.Float32 or DType.BFloat16 || cols % 256 == 0)
        && weight.DType is DType.Float32 or DType.BFloat16 or DType.Q4_0 or DType.Q8_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K
        && weight.Info.ByteSize <= capacityBytes && weight.Info.ByteSize <= int.MaxValue;

    private void EnsureProjectionTile(int tile, int cols, int rows)
    {
        int inputSize = checked(tile * cols), outputSize = checked(tile * rows);
        if (_projectionHostInput.Length < inputSize)
        {
            if (_hasProjectionInput) { _hasProjectionInput = false; _projectionHostInput = []; gpu.Free(_projectionInput); }
            _projectionInput = gpu.Allocate(TensorShape.D1(inputSize), exact: true);
            _hasProjectionInput = true;
            _projectionHostInput = new float[inputSize];
        }
        if (_projectionHostOutput.Length < outputSize)
        {
            if (_hasProjectionOutput) { _hasProjectionOutput = false; _projectionHostOutput = []; gpu.Free(_projectionOutput); }
            _projectionOutput = gpu.Allocate(TensorShape.D1(outputSize), exact: true);
            _hasProjectionOutput = true;
            _projectionHostOutput = new float[outputSize];
        }
    }

    private void ProjectUploadedTile(Qwen4VulkanProjection projection, int tile, int cols, int rows,
        int count, float[] output, int at)
    {
        if (projection.WeightType == DType.Float32)
            gpu.Sgemm(_projectionOutput, _projectionInput, projection.DeviceWeight, tile, cols, rows);
        else if (projection.WeightType == DType.BFloat16)
            gpu.SgemmBf16Full(_projectionOutput, _projectionInput, projection.DeviceWeight, tile, cols, rows);
        else gpu.SgemmQuant(_projectionOutput, _projectionInput, projection.DeviceWeight, tile, cols, rows, projection.WeightType);
        gpu.Download(_projectionOutput, _projectionHostOutput);
        _projectionHostOutput.AsSpan(0, count * rows).CopyTo(output.AsSpan(at * rows));
    }

    /// <summary>Runs eligible mixer projections in bounded prefill tiles.</summary>
    public bool TryProjectBatch(Qwen4ExpTensorRef weight, float[] input, float[] output, int tokens, int cols, int rows)
    {
        if (tokens < 2 || !CanProjectBatch(weight, cols, rows)) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var projection = GetOrCreate(weight, cols, rows);
            int tile = Math.Min(BatchWorkspace.Tokens, tokens);
            EnsureProjectionTile(tile, cols, rows);
            for (int at = 0; at < tokens; at += tile)
            {
                int count = Math.Min(tile, tokens - at);
                input.AsSpan(at * cols, count * cols).CopyTo(_projectionHostInput);
                _projectionHostInput.AsSpan(count * cols, (tile - count) * cols).Clear();
                gpu.UploadInto(_projectionInput, _projectionHostInput);
                ProjectUploadedTile(projection, tile, cols, rows, count, output, at);
            }
            ProjectionBatchCalls++;
            return true;
        }
    }

    /// <summary>Projects two matrices from each uploaded input tile.</summary>
    public bool TryProjectPairBatch(Qwen4ExpTensorRef first, Qwen4ExpTensorRef second, float[] input,
        float[] firstOutput, float[] secondOutput, int tokens, int cols, int firstRows, int secondRows)
    {
        if (tokens < 2 || !CanProjectBatch(first, cols, firstRows) || !CanProjectBatch(second, cols, secondRows)
            || first.Info.ByteSize > capacityBytes - second.Info.ByteSize
            || input.Length < checked(tokens * cols) || firstOutput.Length < checked(tokens * firstRows)
            || secondOutput.Length < checked(tokens * secondRows)) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var a = GetOrCreate(first, cols, firstRows);
            var b = GetOrCreate(second, cols, secondRows);
            int tile = Math.Min(BatchWorkspace.Tokens, tokens);
            EnsureProjectionTile(tile, cols, Math.Max(firstRows, secondRows));
            for (int at = 0; at < tokens; at += tile)
            {
                int count = Math.Min(tile, tokens - at);
                input.AsSpan(at * cols, count * cols).CopyTo(_projectionHostInput);
                _projectionHostInput.AsSpan(count * cols, (tile - count) * cols).Clear();
                gpu.UploadInto(_projectionInput, _projectionHostInput);
                ProjectUploadedTile(a, tile, cols, firstRows, count, firstOutput, at);
                ProjectUploadedTile(b, tile, cols, secondRows, count, secondOutput, at);
            }
            ProjectionBatchCalls += 2;
            return true;
        }
    }

    private static bool SupportsBatch(Qwen4ExpTensorRef weight, int cols) =>
        weight.DType == DType.BFloat16 ||
        (cols % 256 == 0 && weight.DType is DType.Q4_0 or DType.Q8_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K);

    internal long BatchProjectedTokenRows { get; private set; }

    private void ProjectBatch(Tensor output, Tensor input, Qwen4VulkanProjection weight, int tokens, int cols, int rows)
    {
        BatchProjectedTokenRows += tokens;
        if (weight.WeightType == DType.BFloat16)
            gpu.SgemmBf16Full(output, input, weight.DeviceWeight, tokens, cols, rows);
        else
            gpu.SgemmQuant(output, input, weight.DeviceWeight, tokens, cols, rows, weight.WeightType);
    }

    private (int Cols, int Hidden, int Rows) _batchShape;

    /// <summary>Runs routed expert tiles and combines their rows on the device in top-k order.</summary>
    public bool TryRoutedBatch(Qwen4ExpTensorRef gate, Qwen4ExpTensorRef up, Qwen4ExpTensorRef down, int upOffset,
        List<int> experts, int[] counts, int[] pairOf, float[] weights, float[] input, float[] output,
        int tokens, int topK, int cols, int hidden)
    {
        if (tokens < 2 || topK < 1 || !SupportsBatch(gate, cols) || !SupportsBatch(up, cols)
            || !SupportsBatch(down, hidden) || experts.Count == 0
            || (long)tokens * topK * cols > 16 * 1024 * 1024) return false;
        int first = experts[0];
        var g0 = Qwen4VulkanExperts.Slice(gate, first, 0, hidden);
        var u0 = Qwen4VulkanExperts.Slice(up, first, upOffset, hidden);
        var d0 = Qwen4VulkanExperts.Slice(down, first, 0, cols);
        if (g0.Info.ByteSize + u0.Info.ByteSize + d0.Info.ByteSize > capacityBytes
            || g0.Info.ByteSize > int.MaxValue || u0.Info.ByteSize > int.MaxValue || d0.Info.ByteSize > int.MaxValue)
            return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            void Ensure(ref Tensor? tensor, int size)
            {
                if (tensor != null && tensor.ElementCount >= size) return;
                ReplaceBuffer(ref tensor, gpu.Free, () => gpu.Allocate(TensorShape.D1(size), exact: true));
            }
            if (_batch is null || _batchShape != (cols, hidden, cols))
            {
                _batch?.Dispose();
                _batch = null;
                _batch = new BatchWorkspace(gpu, cols, hidden, cols);
                _batchShape = (cols, hidden, cols);
            }
            var batch = _batch;
            Ensure(ref _routePairs, checked(tokens * topK * cols));
            Ensure(ref _routeIds, BatchWorkspace.Tokens);
            Ensure(ref _routeWeights, checked(tokens * topK));
            Ensure(ref _routeOutput, checked(tokens * cols));
            gpu.UploadInto(_routeWeights!, weights.AsSpan(0, tokens * topK));
            foreach (int x in experts)
            {
                int start = counts[x], total = counts[x + 1] - start;
                if (total == 1)
                {
                    _routedSingle++;
                    _routedSingleWeightBytes += g0.Info.ByteSize + u0.Info.ByteSize + d0.Info.ByteSize;
                }
                else if (total >= 2 && total <= 4) _routedTwoToFour++;
                else if (total >= 5 && total <= BatchWorkspace.Tokens) _routedFiveToSixteen++;
                else if (total > BatchWorkspace.Tokens) _routedOverTile++;
                var (g, u, d) = GetRoutedWeights(Qwen4VulkanExperts.Slice(gate, x, 0, hidden),
                    Qwen4VulkanExperts.Slice(up, x, upOffset, hidden), Qwen4VulkanExperts.Slice(down, x, 0, cols), cols, hidden);
                for (int at = 0; at < total; at += BatchWorkspace.Tokens)
                {
                    int n = Math.Min(BatchWorkspace.Tokens, total - at);
                    for (int i = 0; i < n; i++)
                    {
                        int pair = pairOf[start + at + i];
                        _routeTileIds[i] = pair;
                        input.AsSpan(pair / topK * cols, cols).CopyTo(batch.HostInput.AsSpan(i * cols, cols));
                    }
                    gpu.UploadInto(batch.Input, batch.HostInput.AsSpan(0, n * cols));
                    ProjectBatch(batch.Gate, batch.Input, g, n, cols, hidden);
                    ProjectBatch(batch.Up, batch.Input, u, n, cols, hidden);
                    gpu.SiLuMul(batch.Gate, batch.Up, checked(n * hidden));
                    ProjectBatch(batch.Output, batch.Gate, d, n, hidden, cols);
                    gpu.UploadInto(_routeIds!, MemoryMarshal.Cast<int, float>(_routeTileIds.AsSpan(0, n)));
                    gpu.Qwen4RouteCombine(batch.Output, _routePairs!, _routeIds!, _routeWeights!, _routeOutput!,
                        cols, n, topK, reduce: false);
                }
            }
            gpu.Qwen4RouteCombine(_routePairs!, _routePairs!, _routeIds!, _routeWeights!, _routeOutput!,
                cols, tokens, topK, reduce: true);
            gpu.Download(_routeOutput!, output.AsSpan(0, tokens * cols));
            RoutedBatchCalls++;
            return true;
        }
    }

    /// <summary>Runs shared experts in bounded token tiles during layer-major prefill.</summary>
    public bool TrySharedBatch(Qwen4ExpTensorRef gate, Qwen4ExpTensorRef up, Qwen4ExpTensorRef down,
        float[] input, float[] output, int tokens, int cols, int hidden, int rows, bool routedPrefill = false)
    {
        static bool Shape(Qwen4ExpTensorRef w, int cols, int rows) =>
            w.Info.Dimensions.Length == 2 && w.Info.Dimensions[0] == cols && w.Info.Dimensions[1] == rows
            && SupportsBatch(w, cols);
        if (tokens < 2 || (routedPrefill && rows != cols) || !Shape(gate, cols, hidden) || !Shape(up, cols, hidden) || !Shape(down, hidden, rows)
            || gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize > capacityBytes
            || gate.Info.ByteSize > int.MaxValue || up.Info.ByteSize > int.MaxValue || down.Info.ByteSize > int.MaxValue)
            return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var (g, u, d) = routedPrefill ? GetRoutedWeights(gate, up, down, cols, hidden)
                : (GetOrCreate(gate, cols, hidden), GetOrCreate(up, cols, hidden), GetOrCreate(down, hidden, rows));
            if (_batch is null || _batchShape != (cols, hidden, rows))
            {
                _batch?.Dispose();
                _batch = null;
                _batch = new BatchWorkspace(gpu, cols, hidden, rows);
                _batchShape = (cols, hidden, rows);
            }
            var batch = _batch;
            for (int at = 0; at < tokens; at += BatchWorkspace.Tokens)
            {
                int count = Math.Min(BatchWorkspace.Tokens, tokens - at);
                input.AsSpan(at * cols, count * cols).CopyTo(batch.HostInput);
                gpu.UploadInto(batch.Input, batch.HostInput.AsSpan(0, count * cols));
                ProjectBatch(batch.Gate, batch.Input, g, count, cols, hidden);
                ProjectBatch(batch.Up, batch.Input, u, count, cols, hidden);
                gpu.SiLuMul(batch.Gate, batch.Up, checked(count * hidden));
                ProjectBatch(batch.Output, batch.Gate, d, count, hidden, rows);
                gpu.Download(batch.Output, batch.HostOutput.AsSpan(0, count * rows));
                batch.HostOutput.AsSpan(0, count * rows).CopyTo(output.AsSpan(at * rows));
            }
            SharedBatchCalls++;
            return true;
        }
    }

    public bool TryProject(Qwen4ExpTensorRef weight, ReadOnlySpan<float> input, Span<float> output)
    {
        if (weight.Info.Dimensions.Length != 2 || !Qwen4VulkanExperts.Supports(weight.DType)
            || weight.Info.Dimensions[0] != input.Length || weight.Info.Dimensions[1] != output.Length)
            return false;
        long bytes = weight.Info.ByteSize;
        if (bytes > capacityBytes || bytes > int.MaxValue) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            GetOrCreate(weight, input.Length, output.Length).Project(input, output);
            return true;
        }
    }

    public bool TryProjectPair(Qwen4ExpTensorRef first, Qwen4ExpTensorRef second, ReadOnlySpan<float> input,
        Span<float> firstOutput, Span<float> secondOutput)
    {
        if (_scratch is null || first.Info.Dimensions.Length != 2 || second.Info.Dimensions.Length != 2
            || first.Info.Dimensions[0] != input.Length || second.Info.Dimensions[0] != input.Length
            || first.Info.Dimensions[1] != firstOutput.Length || second.Info.Dimensions[1] != secondOutput.Length
            || firstOutput.Length == secondOutput.Length || !Qwen4VulkanExperts.Supports(first.DType)
            || !Qwen4VulkanExperts.Supports(second.DType) || first.Info.ByteSize > int.MaxValue
            || second.Info.ByteSize > int.MaxValue || first.Info.ByteSize > capacityBytes - second.Info.ByteSize) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var a = GetOrCreate(first, input.Length, firstOutput.Length);
            var b = GetOrCreate(second, input.Length, secondOutput.Length);
            return a.TryProjectPairDifferentRows(b, input, firstOutput, secondOutput);
        }
    }

    /// <summary>Runs the shared expert's three projections and activation without intermediate host transfers.</summary>
    public bool TryShared(Qwen4ExpTensorRef gate, Qwen4ExpTensorRef up, Qwen4ExpTensorRef down,
        ReadOnlySpan<float> input, Span<float> output)
    {
        // This path keeps multiple device outputs alive at once.
        if (_scratch is not null) return false;
        if (gate.Info.Dimensions.Length != 2 || up.Info.Dimensions.Length != 2 || down.Info.Dimensions.Length != 2
            || !Qwen4VulkanExperts.Supports(gate.DType) || !Qwen4VulkanExperts.Supports(up.DType) || !Qwen4VulkanExperts.Supports(down.DType))
            return false;
        long hidden = gate.Info.Dimensions[1];
        if (gate.Info.Dimensions[0] != input.Length || up.Info.Dimensions[0] != input.Length || up.Info.Dimensions[1] != hidden
            || down.Info.Dimensions[0] != hidden || down.Info.Dimensions[1] != output.Length || hidden > int.MaxValue)
            return false;
        long total = gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize;
        if (total > capacityBytes || gate.Info.ByteSize > int.MaxValue || up.Info.ByteSize > int.MaxValue || down.Info.ByteSize > int.MaxValue)
            return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var g = GetOrCreate(gate, input.Length, (int)hidden);
            var u = GetOrCreate(up, input.Length, (int)hidden);
            var d = GetOrCreate(down, (int)hidden, output.Length);
            g.ProjectToDevice(input);
            u.ProjectToDevice(input);
            gpu.SiLuMul(g.DeviceOutput, u.DeviceOutput);
            d.ProjectFromDevice(g.DeviceOutput);
            d.DownloadOutput(output);
            return true;
        }
    }

    private Qwen4VulkanProjection GetOrCreate(Qwen4ExpTensorRef weight, int cols, int rows)
    {
        var key = ((nint)weight.DataPtr, rows, cols, weight.DType);
        if (_entries.TryGetValue(key, out var found))
        {
            _hits++;
            _lru.Remove(found);
            _lru.AddFirst(found);
            return found.Value.Projection;
        }
        _misses++;
        long bytes = weight.Info.ByteSize;
        while (_bytes + bytes > capacityBytes && _lru.Last is { } last)
        {
            _entries.Remove(last.Value.Key);
            _lru.RemoveLast();
            _bytes -= last.Value.Bytes;
            last.Value.Projection.Dispose();
            _evictions++;
        }
        long started = ProfileEnabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        var projection = new Qwen4VulkanProjection(gpu, weight, _scratch);
        if (ProfileEnabled) _setupTicks += System.Diagnostics.Stopwatch.GetTimestamp() - started;
        _uploadedBytes += bytes;
        var entry = _lru.AddFirst((key, projection, bytes));
        _entries.Add(key, entry);
        _bytes += bytes;
        return projection;
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            if (ProfileEnabled && (_misses > 0 || _routedAllocations > 0)) WriteProfileLocked(Console.Error);
            foreach (var entry in _lru) entry.Projection.Dispose();
            _routedWeights?.Dispose();
            _routedWeights = null;
            _routedResidentBytes = 0;
            _scratch?.Dispose();
            if (_hasProjectionInput) gpu.Free(_projectionInput);
            if (_hasProjectionOutput) gpu.Free(_projectionOutput);
            _batch?.Dispose();
            _batch = null;
            foreach (var tensor in new[] { _routePairs, _routeIds, _routeWeights, _routeOutput })
                if (tensor != null) gpu.Free(tensor);
            _routePairs = _routeIds = _routeWeights = _routeOutput = null;
            _lru.Clear();
            _entries.Clear();
            _bytes = 0;
        }
    }
}
