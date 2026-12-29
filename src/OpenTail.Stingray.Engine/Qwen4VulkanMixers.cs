using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Bounded device cache for Qwen4 attention and GDN projection matrices.</summary>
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
        var key = ((nint)weight.DataPtr, output.Length, input.Length, weight.DType);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_entries.TryGetValue(key, out var found))
            {
                _lru.Remove(found);
                _lru.AddFirst(found);
                found.Value.Projection.Project(input, output);
                return true;
            }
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
            projection.Project(input, output);
            return true;
        }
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
