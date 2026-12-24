namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// Shared prefix + cache wrapper around <see cref="IWeightLoader"/> for models with a single,
/// fixed weight-name prefix and no fallback-prefix resolution (SD1.5, SDXL, SD3 -- other models
/// like Wan/QwenImage/HunyuanVideo/ControlNet need real multi-prefix fallback for checkpoints
/// distributed under different container conventions, and keep their own `Resolve` logic).
/// Extracted from three byte-identical copies of `GetWeight`/`TryGetWeight`/`_weightCache`.
/// </summary>
internal sealed class CachedWeightReader
{
    private readonly IWeightLoader _weights;
    private readonly string _prefix;
    private readonly Dictionary<string, float[]> _cache = new(StringComparer.Ordinal);

    /// <summary>The prefix this reader prepends to every lookup -- exposed for callers that need
    /// to build a matching cache key of their own (e.g. a separate GPU-upload cache).</summary>
    public string Prefix => _prefix;

    public CachedWeightReader(IWeightLoader weights, string prefix)
    {
        _weights = weights;
        _prefix = prefix;
    }

    /// <summary>Raw (still-quantized) tensor bytes, same name resolution as <see cref="Get"/>.</summary>
    public bool TryGetRaw(string name, out nint data, out long byteLen, out DType dtype, out int rows, out int cols)
        => _weights.TryGetRaw(_prefix + name, out data, out byteLen, out dtype, out rows, out cols);

    /// <inheritdoc cref="IWeightLoader.TryGetHalf"/>
    public bool TryGetHalf(string name, out nint data, out long count) => _weights.TryGetHalf(_prefix + name, out data, out count);

    public bool Contains(string name) => _weights.Contains(_prefix + name);

    public float[] Get(string name)
    {
        string fullName = _prefix + name;
        lock (_cache)
        {
            if (!_cache.TryGetValue(fullName, out var w))
            {
                w = _weights.ReadF32(fullName);
                _cache[fullName] = w;
            }
            return w;
        }
    }

    public float[]? TryGet(string name)
    {
        string fullName = _prefix + name;
        lock (_cache)
        {
            if (_cache.TryGetValue(fullName, out var w)) return w;
            if (_weights.Contains(fullName))
            {
                w = _weights.ReadF32(fullName);
                _cache[fullName] = w;
                return w;
            }
            return null;
        }
    }

    /// <summary>For weights that are uploaded to a GPU and not read again: does not keep the unpacked copy.</summary>
    public float[] GetOnce(string name) => TryGetOnce(name) ?? _weights.ReadF32(_prefix + name);

    /// <inheritdoc cref="GetOnce"/>
    public float[]? TryGetOnce(string name)
    {
        string fullName = _prefix + name;
        lock (_cache)
            if (_cache.TryGetValue(fullName, out var w)) return w;
        return _weights.Contains(fullName) ? _weights.ReadF32(fullName) : null;
    }

    public void Clear()
    {
        lock (_cache) _cache.Clear();
    }
}
