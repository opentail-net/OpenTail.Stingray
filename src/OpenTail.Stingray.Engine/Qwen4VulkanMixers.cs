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
            _lru.Clear();
            _entries.Clear();
            _bytes = 0;
        }
    }
}
