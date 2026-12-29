using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Bounded device cache for Qwen4 single-token projection matrices.</summary>
internal sealed unsafe class Qwen4VulkanMixers(VulkanBackend gpu, long capacityBytes) : IDisposable
{
    private readonly Dictionary<(nint Ptr, int Rows, int Cols, DType Type),
        LinkedListNode<((nint, int, int, DType) Key, Qwen4VulkanProjection Projection, long Bytes)>> _entries = [];
    private readonly LinkedList<((nint, int, int, DType) Key, Qwen4VulkanProjection Projection, long Bytes)> _lru = new();
    private readonly Lock _gate = new();
    private long _bytes;
    private bool _disposed;
    private BatchWorkspace? _batch;
    internal int SharedBatchCalls { get; private set; }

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

    private Tensor _projectionInput = null!, _projectionOutput = null!;
    private float[] _projectionHostInput = [], _projectionHostOutput = [];
    private bool _hasProjectionInput, _hasProjectionOutput;
    internal int ProjectionBatchCalls { get; private set; }

    /// <summary>Runs eligible mixer projections in bounded prefill tiles.</summary>
    public bool TryProjectBatch(Qwen4ExpTensorRef weight, float[] input, float[] output, int tokens, int cols, int rows)
    {
        if (tokens < 2 || weight.Info.Dimensions.Length != 2 || weight.Info.Dimensions[0] != cols
            || weight.Info.Dimensions[1] != rows || (weight.DType != DType.Float32 && cols % 256 != 0)
            || weight.DType is not (DType.Float32 or DType.Q4_0 or DType.Q8_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K)
            || weight.Info.ByteSize > capacityBytes || weight.Info.ByteSize > int.MaxValue)
            return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var projection = GetOrCreate(weight, cols, rows);
            int tile = Math.Min(BatchWorkspace.Tokens, tokens);
            int inputSize = checked(tile * cols), outputSize = checked(tile * rows);
            if (_projectionHostInput.Length < inputSize)
            {
                if (_hasProjectionInput) { gpu.Free(_projectionInput); _hasProjectionInput = false; }
                _projectionInput = gpu.Allocate(TensorShape.D1(inputSize), exact: true);
                _hasProjectionInput = true;
                _projectionHostInput = new float[inputSize];
            }
            if (_projectionHostOutput.Length < outputSize)
            {
                if (_hasProjectionOutput) { gpu.Free(_projectionOutput); _hasProjectionOutput = false; }
                _projectionOutput = gpu.Allocate(TensorShape.D1(outputSize), exact: true);
                _hasProjectionOutput = true;
                _projectionHostOutput = new float[outputSize];
            }
            for (int at = 0; at < tokens; at += tile)
            {
                int count = Math.Min(tile, tokens - at);
                input.AsSpan(at * cols, count * cols).CopyTo(_projectionHostInput);
                _projectionHostInput.AsSpan(count * cols, (tile - count) * cols).Clear();
                gpu.UploadInto(_projectionInput, _projectionHostInput);
                if (projection.WeightType == DType.Float32)
                    gpu.Sgemm(_projectionOutput, _projectionInput, projection.DeviceWeight, tile, cols, rows);
                else gpu.SgemmQuant(_projectionOutput, _projectionInput, projection.DeviceWeight, tile, cols, rows, projection.WeightType);
                gpu.Download(_projectionOutput, _projectionHostOutput);
                _projectionHostOutput.AsSpan(0, count * rows).CopyTo(output.AsSpan(at * rows));
            }
            ProjectionBatchCalls++;
            return true;
        }
    }
    private (int Cols, int Hidden, int Rows) _batchShape;

    /// <summary>Runs shared experts in bounded token tiles during layer-major prefill.</summary>
    public bool TrySharedBatch(Qwen4ExpTensorRef gate, Qwen4ExpTensorRef up, Qwen4ExpTensorRef down,
        float[] input, float[] output, int tokens, int cols, int hidden, int rows)
    {
        static bool Shape(Qwen4ExpTensorRef w, int cols, int rows) =>
            w.Info.Dimensions.Length == 2 && w.Info.Dimensions[0] == cols && w.Info.Dimensions[1] == rows
            && w.DType is DType.Q4_0 or DType.Q8_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K && cols % 256 == 0;
        if (tokens < 2 || !Shape(gate, cols, hidden) || !Shape(up, cols, hidden) || !Shape(down, hidden, rows)
            || gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize > capacityBytes
            || gate.Info.ByteSize > int.MaxValue || up.Info.ByteSize > int.MaxValue || down.Info.ByteSize > int.MaxValue)
            return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var g = GetOrCreate(gate, cols, hidden);
            var u = GetOrCreate(up, cols, hidden);
            var d = GetOrCreate(down, hidden, rows);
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
                if (count < BatchWorkspace.Tokens) batch.HostInput.AsSpan(count * cols).Clear();
                gpu.UploadInto(batch.Input, batch.HostInput);
                gpu.SgemmQuant(batch.Gate, batch.Input, g.DeviceWeight, BatchWorkspace.Tokens, cols, hidden, g.WeightType);
                gpu.SgemmQuant(batch.Up, batch.Input, u.DeviceWeight, BatchWorkspace.Tokens, cols, hidden, u.WeightType);
                gpu.SiLuMul(batch.Gate, batch.Up);
                gpu.SgemmQuant(batch.Output, batch.Gate, d.DeviceWeight, BatchWorkspace.Tokens, hidden, rows, d.WeightType);
                gpu.Download(batch.Output, batch.HostOutput);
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

    /// <summary>Runs the shared expert's three projections and activation without intermediate host transfers.</summary>
    public bool TryShared(Qwen4ExpTensorRef gate, Qwen4ExpTensorRef up, Qwen4ExpTensorRef down,
        ReadOnlySpan<float> input, Span<float> output)
    {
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
            _lru.Remove(found);
            _lru.AddFirst(found);
            return found.Value.Projection;
        }
        long bytes = weight.Info.ByteSize;
        while (_bytes + bytes > capacityBytes && _lru.Last is { } last)
        {
            _entries.Remove(last.Value.Key);
            _lru.RemoveLast();
            _bytes -= last.Value.Bytes;
            last.Value.Projection.Dispose();
        }
        var projection = new Qwen4VulkanProjection(gpu, weight);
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
            foreach (var entry in _lru) entry.Projection.Dispose();
            if (_hasProjectionInput) gpu.Free(_projectionInput);
            if (_hasProjectionOutput) gpu.Free(_projectionOutput);
            _batch?.Dispose();
            _batch = null;
            _lru.Clear();
            _entries.Clear();
            _bytes = 0;
        }
    }
}
