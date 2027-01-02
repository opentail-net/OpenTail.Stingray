using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Reusable single-token projection buffers owned by a routed-expert cache.</summary>
internal sealed class Qwen4VulkanProjectionScratch(VulkanBackend gpu, bool batchPairs = true, bool batchDownloads = true,
    bool pinInputs = true) : IDisposable
{
    internal Lock Gate { get; } = new();
    private readonly Dictionary<(int Cols, int Rows), (Tensor Input, Tensor Output)> _buffers = [];
    private readonly Dictionary<int, Tensor> _pairOutputs = [];
    private bool _disposed;
    internal bool BatchPairs => batchPairs;
    internal bool BatchDownloads => batchDownloads;
    internal bool PinnedInputs => pinInputs && gpu.IsIntegratedGpu;
    internal int WorkspaceCount { get { lock (Gate) return _buffers.Count; } }
    /// <summary>Logical F32 scratch bytes, excluding allocator alignment and driver overhead.</summary>
    internal long LogicalBytes
    {
        get
        {
            lock (Gate)
            {
                long elements = 0;
                foreach (var (cols, rows) in _buffers.Keys) elements += (long)cols + rows;
                foreach (int rows in _pairOutputs.Keys) elements += rows;
                return checked(elements * sizeof(float));
            }
        }
    }

    internal void EnsureAlive() => ObjectDisposedException.ThrowIf(_disposed, this);

    internal Tensor GetPairOutput(int rows)
    {
        lock (Gate)
        {
            EnsureAlive();
            if (!_pairOutputs.TryGetValue(rows, out var output))
                _pairOutputs.Add(rows, output = gpu.Allocate(TensorShape.D1(rows)));
            return output;
        }
    }

    internal (Tensor Input, Tensor Output) Get(VulkanBackend backend, int cols, int rows)
    {
        lock (Gate)
        {
            EnsureAlive();
            if (!ReferenceEquals(backend, gpu)) throw new ArgumentException("Scratch belongs to a different Vulkan backend.", nameof(backend));
            if (_buffers.TryGetValue((cols, rows), out var buffers)) return buffers;
            var input = PinnedInputs ? gpu.AllocatePinned(TensorShape.D1(cols)) : gpu.Allocate(TensorShape.D1(cols));
            try
            {
                var output = gpu.Allocate(TensorShape.D1(rows));
                buffers = (input, output);
                _buffers.Add((cols, rows), buffers);
                return buffers;
            }
            catch { gpu.Free(input); throw; }
        }
    }

    public void Dispose()
    {
        lock (Gate)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var (input, output) in _buffers.Values) { gpu.Free(output); gpu.Free(input); }
            foreach (var output in _pairOutputs.Values) gpu.Free(output);
            _buffers.Clear();
            _pairOutputs.Clear();
        }
    }
}

/// <summary>Vulkan implementation of the Qwen4 output projection. The trunk remains on the CPU.</summary>
internal sealed unsafe class Qwen4VulkanProjection : IDisposable
{
    private readonly VulkanBackend _gpu;
    private readonly Tensor _weight, _input, _output;
    private readonly DType _dtype;
    private readonly int _cols, _rows;
    private readonly Lock _gate;
    private readonly Qwen4VulkanProjectionScratch? _scratch;
    private bool _disposed;
    private Tensor? _batchInput, _batchOutput;
    private float[] _batchHost = [];
    internal int BatchCalls { get; private set; }

    public Qwen4VulkanProjection(VulkanBackend gpu, Qwen4ExpTensorRef weight, Qwen4VulkanProjectionScratch? scratch = null)
    {
        _gpu = gpu;
        _scratch = scratch;
        _gate = scratch?.Gate ?? new Lock();
        _dtype = weight.DType;
        if (_dtype is not (DType.Float32 or DType.Float16 or DType.BFloat16 or DType.Q8_0 or DType.Q4_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K))
            throw new NotSupportedException($"Vulkan Qwen4 output projection does not support {_dtype}.");
        if (weight.Info.Dimensions.Length != 2) throw new ArgumentException("Expected a matrix.", nameof(weight));
        _cols = checked((int)weight.Info.Dimensions[0]);
        _rows = checked((int)weight.Info.Dimensions[1]);
        int bytes = checked((int)DTypeInfo.ByteSize((long)_cols * _rows, _dtype));
        _weight = gpu.UploadRaw(new ReadOnlySpan<byte>(weight.DataPtr, bytes), TensorShape.D1(bytes), _dtype, exact: true);
        try
        {
            if (scratch is not null) (_input, _output) = scratch.Get(gpu, _cols, _rows);
            else
            {
                _input = gpu.Allocate(TensorShape.D1(_cols));
                try { _output = gpu.Allocate(TensorShape.D1(_rows)); }
                catch { gpu.Free(_input); throw; }
            }
        }
        catch { gpu.Free(_weight); throw; }
    }

    private void UploadInput(ReadOnlySpan<float> input)
    {
        // Shared scratch is used under its lock, and each projection waits for GPU completion.
        // On an iGPU the pinned input can be written directly without a transfer submission.
        if (_scratch?.PinnedInputs == true) _gpu.WritePinned(_input, input);
        else _gpu.UploadInto(_input, input);
    }

    public void Project(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Length != _cols || output.Length != _rows) throw new ArgumentException("Projection shape mismatch.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _scratch?.EnsureAlive();
            UploadInput(input);
            _gpu.MatMul(_output, _weight, _input, _dtype);
            _gpu.Download(_output, output);
        }
    }

    /// <summary>Whether a projection can overwrite this projection's input workspace.</summary>
    internal bool SharesInputWorkspace(Qwen4VulkanProjection other) =>
        _scratch is not null && ReferenceEquals(_scratch, other._scratch) && _cols == other._cols && _rows == other._rows;

    /// <summary>Projects the same input through two matrices sharing one scratch workspace.
    /// A caller may retain the upload only while no other projection has written to this workspace.</summary>
    internal bool TryProjectPair(Qwen4VulkanProjection other, ReadOnlySpan<float> input, Span<float> first, Span<float> second,
        bool inputAlreadyUploaded = false)
    {
        if (!SharesInputWorkspace(other)) return false;
        if (input.Length != _cols || first.Length != _rows || second.Length != _rows)
            throw new ArgumentException("Projection shape mismatch.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ObjectDisposedException.ThrowIf(other._disposed, other);
            _scratch!.EnsureAlive();
            if (!inputAlreadyUploaded) UploadInput(input);
            if (_scratch.BatchPairs)
            {
                Tensor secondOutput = _scratch.GetPairOutput(_rows);
                // The two dispatches read the same input and write independent outputs.
                _gpu.BeginRecord();
                try
                {
                    _gpu.MatMul(_output, _weight, _input, _dtype);
                    _gpu.MatMul(secondOutput, other._weight, _input, other._dtype);
                    _gpu.RecordComputeToTransferBarrier();
                    if (_scratch.BatchDownloads)
                        _gpu.RecordDownloadPairToStaging(_output, secondOutput, _rows);
                }
                finally { _gpu.EndRecordAndSubmit(); }
                if (_scratch.BatchDownloads)
                {
                    _gpu.ReadPairFromStaging(first, second);
                }
                else
                {
                    _gpu.Download(_output, first);
                    _gpu.Download(secondOutput, second);
                }
            }
            else
            {
                _gpu.MatMul(_output, _weight, _input, _dtype);
                _gpu.Download(_output, first);
                _gpu.MatMul(_output, other._weight, _input, other._dtype);
                _gpu.Download(_output, second);
            }
            return true;
        }
    }

    /// <summary>Runs routed gate, up, activation and down without downloading the intermediate rows.</summary>
    internal bool TryRoutedDeviceActivation(Qwen4VulkanProjection up, Qwen4VulkanProjection down,
        ReadOnlySpan<float> input, Span<float> output, bool inputAlreadyUploaded)
    {
        if (_scratch is not { BatchPairs: true } || !SharesInputWorkspace(up)
            || !ReferenceEquals(_scratch, down._scratch) || _cols == _rows
            || down._cols != _rows || down._rows != _cols) return false;
        if (input.Length != _cols || output.Length != _cols) throw new ArgumentException("Projection shape mismatch.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ObjectDisposedException.ThrowIf(up._disposed, up);
            ObjectDisposedException.ThrowIf(down._disposed, down);
            _scratch.EnsureAlive();
            if (!inputAlreadyUploaded) UploadInput(input);
            Tensor upOutput = _scratch.GetPairOutput(_rows);
            _gpu.BeginRecord();
            try
            {
                _gpu.MatMul(_output, _weight, _input, _dtype);
                _gpu.MatMul(upOutput, up._weight, _input, up._dtype);
                _gpu.RecordBarrier();
                _gpu.SiLuMul(_output, upOutput, _rows);
                _gpu.RecordBarrier();
                _gpu.MatMul(down._output, down._weight, _output, down._dtype);
                _gpu.RecordComputeToTransferBarrier();
            }
            finally { _gpu.EndRecordAndSubmit(); }
            _gpu.Download(down._output, output);
            return true;
        }
    }

    internal bool CanReload(Qwen4ExpTensorRef weight) =>
        weight.DType == _dtype && weight.Info.Dimensions.Length == 2
        && weight.Info.Dimensions[0] == _cols && weight.Info.Dimensions[1] == _rows;

    /// <summary>Projects one input into different-sized outputs using shared scratch.</summary>
    internal bool TryProjectPairDifferentRows(Qwen4VulkanProjection other, ReadOnlySpan<float> input,
        Span<float> first, Span<float> second)
    {
        if (_scratch is null || !ReferenceEquals(_scratch, other._scratch) || _cols != other._cols || _rows == other._rows)
            return false;
        if (input.Length != _cols || first.Length != _rows || second.Length != other._rows)
            throw new ArgumentException("Projection shape mismatch.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ObjectDisposedException.ThrowIf(other._disposed, other);
            _scratch.EnsureAlive();
            UploadInput(input);
            _gpu.BeginRecord();
            try
            {
                _gpu.MatMul(_output, _weight, _input, _dtype);
                _gpu.MatMul(other._output, other._weight, _input, other._dtype);
                _gpu.RecordComputeToTransferBarrier();
            }
            finally { _gpu.EndRecordAndSubmit(); }
            _gpu.Download(_output, first);
            _gpu.Download(other._output, second);
            return true;
        }
    }

    /// <summary>Replaces an idle projection's weights without reallocating its device buffer.</summary>
    internal void Reload(Qwen4ExpTensorRef weight)
    {
        if (!CanReload(weight)) throw new ArgumentException("Projection weight shape or type differs.", nameof(weight));
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _scratch?.EnsureAlive();
            _gpu.UploadRawInto(_weight, new ReadOnlySpan<byte>(weight.DataPtr, checked((int)weight.Info.ByteSize)));
        }
    }

    // Used under the projection cache's lock to keep intermediate activations on the device.
    /// <summary>Projects a bounded tile of prefill or verification rows.</summary>
    public bool TryProjectBatch(float[] input, float[] output, int tokens)
    {
        if (tokens < 1 || (long)tokens * _cols > input.Length || (long)tokens * _rows > output.Length)
            return false;
        if (tokens == 1)
        {
            Project(input.AsSpan(0, _cols), output.AsSpan(0, _rows));
            return true;
        }
        if (_dtype == DType.Float16 || (_dtype is not (DType.Float32 or DType.BFloat16) && _cols % 256 != 0)
            || 16L * _rows > 16 * 1024 * 1024) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            const int tile = 16;
            _batchInput ??= _gpu.Allocate(TensorShape.D1(checked(tile * _cols)), exact: true);
            _batchOutput ??= _gpu.Allocate(TensorShape.D1(checked(tile * _rows)), exact: true);
            if (_batchHost.Length == 0) _batchHost = new float[tile * _cols];
            for (int at = 0; at < tokens; at += tile)
            {
                int count = Math.Min(tile, tokens - at);
                input.AsSpan(at * _cols, count * _cols).CopyTo(_batchHost);
                _batchHost.AsSpan(count * _cols).Clear();
                _gpu.UploadInto(_batchInput, _batchHost);
                if (_dtype == DType.Float32) _gpu.Sgemm(_batchOutput, _batchInput, _weight, tile, _cols, _rows);
                else if (_dtype == DType.BFloat16) _gpu.SgemmBf16Full(_batchOutput, _batchInput, _weight, tile, _cols, _rows);
                else _gpu.SgemmQuant(_batchOutput, _batchInput, _weight, tile, _cols, _rows, _dtype);
                _gpu.Download(_batchOutput, output.AsSpan(at * _rows, count * _rows));
            }
            BatchCalls++;
            return true;
        }
    }

    internal Tensor DeviceOutput => _scratch is null ? _output : throw new InvalidOperationException("Shared scratch cannot escape the projection.");
    internal Tensor DeviceWeight => _weight;
    internal DType WeightType => _dtype;

    internal void ProjectToDevice(ReadOnlySpan<float> input)
    {
        if (_scratch is not null) throw new InvalidOperationException("Shared scratch cannot escape the projection.");
        if (input.Length != _cols) throw new ArgumentException("Projection input shape mismatch.");
        _gpu.UploadInto(_input, input);
        _gpu.MatMul(_output, _weight, _input, _dtype);
    }

    internal void ProjectFromDevice(Tensor input)
    {
        if (_scratch is not null) throw new InvalidOperationException("Shared scratch cannot escape the projection.");
        if (input.ElementCount != _cols) throw new ArgumentException("Projection input shape mismatch.");
        _gpu.MatMul(_output, _weight, input, _dtype);
    }

    internal void DownloadOutput(Span<float> output)
    {
        if (_scratch is not null) throw new InvalidOperationException("Shared scratch cannot escape the projection.");
        if (output.Length != _rows) throw new ArgumentException("Projection output shape mismatch.");
        _gpu.Download(_output, output);
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            if (_batchInput != null) _gpu.Free(_batchInput);
            if (_batchOutput != null) _gpu.Free(_batchOutput);
            if (_scratch is null)
            {
                _gpu.Free(_output);
                _gpu.Free(_input);
            }
            _gpu.Free(_weight);
        }
    }
}
