namespace OpenTail.Stingray.Engine;

/// <summary>Recency order for the global cache and each layer's entries.</summary>
internal sealed class Qwen4ExpertCachePolicy
{
    private readonly LinkedList<(int Layer, int Expert)> _global = new();
    private readonly Dictionary<int, LinkedList<(int Layer, int Expert)>> _layers = [];
    private readonly Dictionary<(int Layer, int Expert), (LinkedListNode<(int Layer, int Expert)> Global,
        LinkedListNode<(int Layer, int Expert)> Local)> _nodes = [];

    public void Add((int Layer, int Expert) key)
    {
        if (_nodes.ContainsKey(key)) throw new ArgumentException("Duplicate expert.", nameof(key));
        if (!_layers.TryGetValue(key.Layer, out var layer)) _layers.Add(key.Layer, layer = new());
        _nodes.Add(key, (_global.AddFirst(key), layer.AddFirst(key)));
    }

    public void Touch((int Layer, int Expert) key)
    {
        var nodes = _nodes[key];
        var layer = _layers[key.Layer];
        _global.Remove(nodes.Global);
        _global.AddFirst(nodes.Global);
        layer.Remove(nodes.Local);
        layer.AddFirst(nodes.Local);
    }

    public (int Layer, int Expert) SelectVictim(int layer, ReadOnlySpan<int> routed, bool layerAware)
    {
        var oldest = _global.Last ?? throw new InvalidOperationException("Empty expert cache.");
        if (!layerAware) return oldest.Value;
        // Search only this layer first, in the same order as the global LRU.
        if (_layers.TryGetValue(layer, out var local))
            for (var node = local.Last; node is not null; node = node.Previous)
                if (!routed.Contains(node.Value.Expert)) return node.Value;
        // All current-layer entries are protected, or this layer is absent.
        for (var node = oldest; node is not null; node = node.Previous)
            if (node.Value.Layer != layer || !routed.Contains(node.Value.Expert)) return node.Value;
        return oldest.Value;
    }

    public void Remove((int Layer, int Expert) key)
    {
        var nodes = _nodes[key];
        var layer = _layers[key.Layer];
        _global.Remove(nodes.Global);
        layer.Remove(nodes.Local);
        _nodes.Remove(key);
        if (layer.Count == 0) _layers.Remove(key.Layer);
    }

    public void Clear()
    {
        _global.Clear();
        _layers.Clear();
        _nodes.Clear();
    }
}
