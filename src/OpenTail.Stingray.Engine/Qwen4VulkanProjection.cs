using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Vulkan implementation of the Qwen4 output projection. The trunk remains on the CPU.</summary>
internal sealed unsafe class Qwen4VulkanProjection : IDisposable
{
    private readonly VulkanBackend _gpu;
    private readonly Tensor _weight, _input, _output;
    private readonly DType _dtype;
    private readonly int _cols, _rows;
    private readonly Lock _gate = new();
    private bool _disposed;
    private Tensor? _batchInput, _batchOutput;
    private float[] _batchHost = [];
    internal int BatchCalls { get; private set; }

    public Qwen4VulkanProjection(VulkanBackend gpu, Qwen4ExpTensorRef weight)
    {
        _gpu = gpu;
        _dtype = weight.DType;
        if (_dtype is not (DType.Float32 or DType.Float16 or DType.Q8_0 or DType.Q4_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K))
            throw new NotSupportedException($"Vulkan Qwen4 output projection does not support {_dtype}.");
        if (weight.Info.Dimensions.Length != 2) throw new ArgumentException("Expected a matrix.", nameof(weight));
        _cols = checked((int)weight.Info.Dimensions[0]);
        _rows = checked((int)weight.Info.Dimensions[1]);
        int bytes = checked((int)DTypeInfo.ByteSize((long)_cols * _rows, _dtype));
        _weight = gpu.UploadRaw(new ReadOnlySpan<byte>(weight.DataPtr, bytes), TensorShape.D1(bytes), _dtype, exact: true);
        try
        {
            _input = gpu.Allocate(TensorShape.D1(_cols));
            try { _output = gpu.Allocate(TensorShape.D1(_rows)); }
            catch { gpu.Free(_input); throw; }
        }
        catch { gpu.Free(_weight); throw; }
    }

    public void Project(ReadOnlySpan<float> input, Span<float> output)
    {
        if (input.Length != _cols || output.Length != _rows) throw new ArgumentException("Projection shape mismatch.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _gpu.UploadInto(_input, input);
            _gpu.MatMul(_output, _weight, _input, _dtype);
            _gpu.Download(_output, output);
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
        if (_dtype == DType.Float16 || (_dtype != DType.Float32 && _cols % 256 != 0)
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
                else _gpu.SgemmQuant(_batchOutput, _batchInput, _weight, tile, _cols, _rows, _dtype);
                _gpu.Download(_batchOutput, output.AsSpan(at * _rows, count * _rows));
            }
            BatchCalls++;
            return true;
        }
    }

    internal Tensor DeviceOutput => _output;
    internal Tensor DeviceWeight => _weight;
    internal DType WeightType => _dtype;

    internal void ProjectToDevice(ReadOnlySpan<float> input)
    {
        if (input.Length != _cols) throw new ArgumentException("Projection input shape mismatch.");
        _gpu.UploadInto(_input, input);
        _gpu.MatMul(_output, _weight, _input, _dtype);
    }

    internal void ProjectFromDevice(Tensor input)
    {
        if (input.ElementCount != _cols) throw new ArgumentException("Projection input shape mismatch.");
        _gpu.MatMul(_output, _weight, input, _dtype);
    }

    internal void DownloadOutput(Span<float> output)
    {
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
            _gpu.Free(_output);
            _gpu.Free(_input);
            _gpu.Free(_weight);
        }
    }
}
