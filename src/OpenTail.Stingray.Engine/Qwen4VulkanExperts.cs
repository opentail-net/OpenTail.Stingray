using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Bounded Vulkan cache of the three projections for each routed Qwen4 expert.</summary>
internal sealed unsafe class Qwen4VulkanExperts(VulkanBackend gpu, int capacity = Qwen4VulkanExperts.DefaultCapacity,
    bool layerAware = true) : IDisposable
{
    internal const int DefaultCapacity = 384;
    private sealed class Entry(Qwen4VulkanProjection gate, Qwen4VulkanProjection up, Qwen4VulkanProjection down) : IDisposable
    {
        public readonly Qwen4VulkanProjection Gate = gate, Up = up, Down = down;
        public void Dispose() { Down.Dispose(); Up.Dispose(); Gate.Dispose(); }
    }

    private readonly Dictionary<(int Layer, int Expert), LinkedListNode<((int, int) Key, Entry Value)>> _entries = [];
    private readonly LinkedList<((int, int) Key, Entry Value)> _lru = new();
    private readonly Lock _gate = new();
    private bool _disposed;
    private long _hits, _misses, _evictions, _uploadedWeightBytes;
    internal Action<int, int>? TraceExpert { get; init; }

    internal (long Hits, long Misses, long Evictions, long UploadedWeightBytes, int Entries) CacheStats
    {
        get { lock (_gate) return (_hits, _misses, _evictions, _uploadedWeightBytes, _entries.Count); }
    }

    internal static bool Supports(DType type) => type is DType.Float32 or DType.Float16 or DType.Q8_0
        or DType.Q4_0 or DType.Q4_K or DType.Q5_K or DType.Q6_K;

    internal static Qwen4ExpTensorRef Slice(Qwen4ExpTensorRef tensor, int expert, int row, int rows)
    {
        int cols = checked((int)tensor.Info.Dimensions[0]);
        long rowBytes = DTypeInfo.ByteSize(cols, tensor.DType);
        int allRows = checked((int)tensor.Info.Dimensions[1]);
        byte* ptr = tensor.DataPtr + ((long)expert * allRows + row) * rowBytes;
        var info = tensor.Info with { NDimensions = 2, Dimensions = [cols, rows] };
        return new Qwen4ExpTensorRef(tensor.Name, info, ptr);
    }

    private Entry Get(Qwen4ExpLayerTensors layer, int expert, int intermediate, int embed, bool separate,
        ReadOnlySpan<int> routed)
    {
        TraceExpert?.Invoke(layer.LayerIndex, expert);
        var key = (layer.LayerIndex, expert);
        if (_entries.TryGetValue(key, out var found))
        {
            _hits++;
            _lru.Remove(found);
            _lru.AddFirst(found);
            return found.Value.Value;
        }
        _misses++;
        var gate = Slice(separate ? layer.FfnGateExps!.Value : layer.FfnGateUpExps!.Value, expert, 0, intermediate);
        var up = Slice(separate ? layer.FfnUpExps!.Value : layer.FfnGateUpExps!.Value, expert, separate ? 0 : intermediate, intermediate);
        var down = Slice(layer.FfnDownExps!.Value, expert, 0, embed);
        if (_entries.Count >= Math.Max(1, capacity))
        {
            var last = SelectVictim(layer.LayerIndex, routed);
            _entries.Remove(last.Value.Key);
            _lru.Remove(last);
            last.Value.Value.Dispose();
            _evictions++;
        }
        var g = new Qwen4VulkanProjection(gpu, gate);
        Qwen4VulkanProjection? u = null;
        try
        {
            u = new Qwen4VulkanProjection(gpu, up);
            var d = new Qwen4VulkanProjection(gpu, down);
            var entry = new Entry(g, u, d);
            _entries.Add(key, _lru.AddFirst((key, entry)));
            _uploadedWeightBytes += gate.Info.ByteSize + up.Info.ByteSize + down.Info.ByteSize;
            return entry;
        }
        catch { u?.Dispose(); g.Dispose(); throw; }
    }

    private LinkedListNode<((int, int) Key, Entry Value)> SelectVictim(int layer, ReadOnlySpan<int> routed)
    {
        var oldest = _lru.Last!;
        if (!layerAware) return oldest;
        // The current layer will be revisited after the other layers. Evict its
        // unused experts first, while preserving all experts selected for this call.
        LinkedListNode<((int, int) Key, Entry Value)>? fallback = null;
        for (var node = oldest; node is not null; node = node.Previous)
        {
            var (candidateLayer, expert) = node.Value.Key;
            if (candidateLayer == layer && routed.Contains(expert)) continue;
            fallback ??= node;
            if (candidateLayer == layer) return node;
        }
        return fallback ?? oldest;
    }

    public void Run(Qwen4ExpLayerTensors layer, ReadOnlySpan<float> input, Span<float> output,
        ReadOnlySpan<int> indices, ReadOnlySpan<float> weights, int intermediate, bool separate,
        Span<float> gate, Span<float> up, Span<float> down)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            for (int k = 0; k < indices.Length; k++)
            {
                Entry entry = Get(layer, indices[k], intermediate, input.Length, separate, indices);
                entry.Gate.Project(input, gate);
                entry.Up.Project(input, up);
                for (int i = 0; i < intermediate; i++)
                {
                    float g = gate[i];
                    gate[i] = g / (1 + MathF.Exp(-g)) * up[i];
                }
                entry.Down.Project(gate, down);
                System.Numerics.Tensors.TensorPrimitives.MultiplyAdd(down, weights[k], output, output);
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var node in _lru) node.Value.Dispose();
            _lru.Clear();
            _entries.Clear();
        }
    }
}
