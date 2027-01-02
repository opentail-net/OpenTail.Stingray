using System.Runtime.InteropServices;
using System.Text.Json;
using OpenTail.Stingray.Core;

namespace OpenTail.Stingray.Engine;

/// <summary>Row-addressable PLE table, whose rows may live in separate mapped shards.</summary>
internal unsafe interface IQwen4PleTable
{
    GgufTensorInfo PleInfo { get; }
    byte* GetPleRow(long row);
}

/// <summary>Native, memory-mapped Qwen4 MoE checkpoint with canonical runtime tensor names.</summary>
internal sealed unsafe class Qwen4SafeTensorsSource : IModelTensorSource, IQwen4PleTable, IDisposable
{
    private sealed record Binding(Qwen4TensorMapping Map, int[] Shape, DType SourceType);
    private readonly SafetensorsLoader _loader;
    private readonly Dictionary<string, GgufTensorInfo> _infos = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Binding> _bindings = new(StringComparer.Ordinal);
    private readonly Dictionary<string, nint> _copies = new(StringComparer.Ordinal);
    private long _copyBytes;
    private readonly List<(long End, nint Pointer)> _pleShards = [];
    private readonly Lock _gate = new();
    private readonly int _keyHeads, _valueHeads, _headDim, _hiddenSize, _convKernel, _hcWidth, _pleConvKernel, _experts, _moeWidth, _sharedWidth,
        _attnHeads, _kvHeads, _attnHeadDim, _indexHeads, _indexDim, _vocab, _hcRank, _hcCount;
    private bool _disposed;
    public IReadOnlyList<GgufTensorInfo> Tensors => _infos.Values.ToArray();
    public IReadOnlyDictionary<string, object> Metadata { get; }
    public GgufTensorInfo PleInfo { get; }
    internal (int Tensors, long Bytes) TransformedWeightStats
    {
        get { lock (_gate) return (_copies.Count, _copyBytes); }
    }

    public static bool IsCheckpoint(string path)
    {
        string config = Path.Combine(path, "config.json");
        if (!Directory.Exists(path) || !File.Exists(config)) return false;
        using var json = JsonDocument.Parse(File.ReadAllBytes(config));
        return json.RootElement.TryGetProperty("model_type", out var type) && type.GetString() == "qwen4_moe";
    }

    public static Qwen4SafeTensorsSource Open(string directory)
    {
        using var config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        var loader = SafetensorsLoader.OpenDirectory(directory);
        try { return new Qwen4SafeTensorsSource(loader, config.RootElement); }
        catch { loader.Dispose(); throw; }
    }

    private Qwen4SafeTensorsSource(SafetensorsLoader loader, JsonElement root)
    {
        _loader = loader;
        var t = root.GetProperty("text_config");
        _keyHeads = t.GetProperty("linear_num_key_heads").GetInt32();
        _valueHeads = t.GetProperty("linear_num_value_heads").GetInt32();
        _headDim = t.GetProperty("linear_value_head_dim").GetInt32();
        _hiddenSize = t.GetProperty("hidden_size").GetInt32();
        _convKernel = t.GetProperty("linear_conv_kernel_dim").GetInt32();
        _hcWidth = checked(_hiddenSize * t.GetProperty("hc_count").GetInt32());
        _pleConvKernel = t.GetProperty("ple_conv_kernel_size").GetInt32();
        _experts = t.GetProperty("num_experts").GetInt32();
        _moeWidth = t.GetProperty("moe_intermediate_size").GetInt32();
        _sharedWidth = t.GetProperty("shared_expert_intermediate_size").GetInt32();
        _attnHeads = t.GetProperty("num_attention_heads").GetInt32();
        _kvHeads = t.GetProperty("num_key_value_heads").GetInt32();
        _attnHeadDim = t.GetProperty("head_dim").GetInt32();
        _indexHeads = t.GetProperty("indexer_n_heads").GetInt32();
        _indexDim = t.GetProperty("indexer_head_dim").GetInt32();
        _vocab = t.GetProperty("vocab_size").GetInt32();
        _hcRank = t.GetProperty("hc_lowrank").GetInt32();
        _hcCount = t.GetProperty("hc_count").GetInt32();
        if (_keyHeads <= 0 || _valueHeads <= 0 || _headDim <= 0 || _hiddenSize <= 0 || _convKernel <= 0
            || _hcWidth <= 0 || _pleConvKernel <= 0 || _valueHeads % _keyHeads != 0)
            throw new NotSupportedException("Invalid GDN heads.");
        int indexRows = checked(t.GetProperty("indexer_n_heads").GetInt32() * t.GetProperty("indexer_head_dim").GetInt32());
        string[] all = loader.TensorNames.ToArray();
        string Constant(string suffix) => all.Single(n => n.EndsWith(".ple_embedding." + suffix, StringComparison.Ordinal));
        long[] ReadIntegers(string name)
        {
            if (!loader.TryGetMappedPointer(name, out byte* p, out long bytes, out string type) || type != "I64" || bytes % 8 != 0)
                throw new InvalidDataException($"Invalid PLE constant {name}.");
            return new ReadOnlySpan<long>(p, checked((int)(bytes / 8))).ToArray();
        }
        uint[] offsets = ReadIntegers(Constant("ngram_heads_offsets")).Select(v => checked((uint)v)).ToArray();
        uint[] vocabSizes = ReadIntegers(Constant("ngram_heads_vocab_sizes")).Select(v => checked((uint)v)).ToArray();
        Metadata = Qwen4SafeTensorsConfig.Read(root,
            ReadIntegers(Constant("layer_multipliers")).Select(v => checked((ulong)v)).ToArray(), offsets, vocabSizes);

        var shards = new SortedDictionary<int, string>();
        foreach (string name in all)
        {
            const string marker = ".ngram_embedding.shard_";
            int markerAt = name.IndexOf(marker, StringComparison.Ordinal);
            if (markerAt >= 0)
            {
                string suffix = name[(markerAt + marker.Length)..];
                if (!suffix.EndsWith(".weight", StringComparison.Ordinal) ||
                    !int.TryParse(suffix[..^7], out int shard) || !shards.TryAdd(shard, name))
                    throw new InvalidDataException($"Invalid PLE shard {name}.");
                continue;
            }
            foreach (var map in Qwen4SafeTensorsNames.Map(name, indexRows))
            {
                DType sourceType = ParseType(loader.GetDtype(name));
                int[] shape = loader.GetShape(name);
                ValidateGlobalShape(name, shape);
                ValidateHyperConnectionShape(name, shape);
                ValidateAttentionShape(name, shape);
                if (shape.Length == 0) throw new InvalidDataException($"Scalar weight {name}.");
                if (map.FirstRow != 0 || map.RowCount != 0)
                {
                    shape = (int[])shape.Clone();
                    int count = map.RowCount < 0 ? shape[0] - map.FirstRow : map.RowCount;
                    if (count <= 0 || map.FirstRow + count > shape[0]) throw new InvalidDataException($"Invalid split {name}.");
                    shape[0] = count;
                }
                if (name.EndsWith(".conv1d.weight", StringComparison.Ordinal) && shape.Length == 3 && shape[1] == 1)
                    shape = [shape[0], shape[2]];
                if (name.EndsWith(".shared_expert_gate.weight", StringComparison.Ordinal) && shape.Length == 2 && shape[0] == 1)
                    shape = [shape[1]];
                ValidateGdnTransformShape(name, shape, map.Transform);
                ValidatePleShape(name, shape);
                ValidateMoeShape(name, shape);
                DType type = map.Transform is Qwen4TensorTransform.AddOne or Qwen4TensorTransform.NegativeExp
                    ? DType.Float32 : sourceType;
                long[] dims = shape.Reverse().Select(v => (long)v).ToArray();
                if (!_infos.TryAdd(map.Target, new GgufTensorInfo(map.Target, dims.Length, dims, type, 0)))
                    throw new InvalidDataException($"Duplicate Qwen4 tensor {map.Target}.");
                _bindings.Add(map.Target, new Binding(map, shape, sourceType));
            }
        }
        if (shards.Count == 0) throw new InvalidDataException("Missing Qwen4 PLE shards.");
        long rows = 0;
        int width = 0, expectedIndex = 0;
        DType pleType = DType.BFloat16;
        foreach (var (index, name) in shards)
        {
            if (index != expectedIndex++) throw new InvalidDataException("Noncontiguous PLE shards.");
            int[] shape = loader.GetShape(name);
            DType type = ParseType(loader.GetDtype(name));
            if (shape.Length != 2 || shape[0] <= 0 || shape[1] <= 0 || (width != 0 && (shape[1] != width || type != pleType)))
                throw new InvalidDataException($"Inconsistent PLE shard {name}.");
            width = shape[1]; pleType = type;
            if (!loader.TryGetMappedPointer(name, out byte* ptr, out _, out _)) throw new InvalidDataException(name);
            rows = checked(rows + shape[0]);
            _pleShards.Add((rows, (nint)ptr));
        }
        int expectedWidth = (int)Metadata["qwen4exp.embedding_length_per_layer_input"];
        if (width != expectedWidth)
            throw new InvalidDataException($"PLE shard width {width} does not match configured head width {expectedWidth}.");
        for (int h = 0; h < offsets.Length; h++)
            if (vocabSizes[h] == 0 || (ulong)offsets[h] + vocabSizes[h] > (ulong)rows)
                throw new InvalidDataException($"PLE head {h} range exceeds the {rows} available rows or has zero vocabulary.");
        PleInfo = new GgufTensorInfo("per_layer_token_embd.weight", 2, [width, rows], pleType, 0);
    }

    private void ValidateHyperConnectionShape(string name, int[] shape)
    {
        int marker = name.LastIndexOf("_hyper_connection.", StringComparison.Ordinal);
        if (marker < 0) return;
        string kind = name[(marker + "_hyper_connection.".Length)..];
        bool Matrix(int rows, int cols) => shape.Length == 2 && shape[0] == rows && shape[1] == cols;
        bool valid = kind switch
        {
            "hc_norm.weight" => shape.Length == 1 && shape[0] == _hcWidth,
            "input_mix_weight_down.weight" => Matrix(_hcRank, _hcWidth),
            "input_mix_weight_up.weight" => Matrix(_hcWidth, _hcRank),
            "block_inject_weight.weight" => Matrix(_hcCount, _hcWidth),
            _ => true,
        };
        if (!valid) throw new InvalidDataException($"Invalid hyper-connection shape for {name}: [{string.Join(", ", shape)}].");
    }

    private void ValidateGlobalShape(string name, int[] shape)
    {
        bool Matrix(int rows, int cols) => shape.Length == 2 && shape[0] == rows && shape[1] == cols;
        bool valid = name switch
        {
            "lm_head.weight" or "model.language_model.embed_tokens.weight" =>
                _vocab > 0 && Matrix(_vocab, _hiddenSize),
            "model.language_model.hyper_connection_mixer.hc_norm.weight" =>
                shape.Length == 1 && shape[0] == _hcWidth,
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight" =>
                _hcRank > 0 && Matrix(_hcRank, _hcWidth),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight" =>
                _hcRank > 0 && Matrix(_hcWidth, _hcRank),
            _ => true,
        };
        if (!valid) throw new InvalidDataException($"Invalid global shape for {name}: [{string.Join(", ", shape)}].");
    }

    private void ValidateAttentionShape(string name, int[] shape)
    {
        if (!name.Contains(".self_attn.", StringComparison.Ordinal)) return;
        bool Matrix(long rows, long cols) => shape.Length == 2 && shape[0] == rows && shape[1] == cols;
        bool Vector(int width) => width > 0 && shape.Length == 1 && shape[0] == width;
        long q = (long)_attnHeads * _attnHeadDim, kv = (long)_kvHeads * _attnHeadDim;
        long indexQ = (long)_indexHeads * _indexDim;
        bool valid = name[(name.LastIndexOf(".self_attn.", StringComparison.Ordinal) + 11)..] switch
        {
            "q_proj.weight" => q > 0 && Matrix(2 * q, _hiddenSize),
            "k_proj.weight" or "v_proj.weight" => kv > 0 && Matrix(kv, _hiddenSize),
            "o_proj.weight" => q > 0 && Matrix(_hiddenSize, q),
            "q_norm.weight" or "k_norm.weight" => Vector(_attnHeadDim),
            "indexer.index_qk_proj.weight" => indexQ > 0 && _indexDim > 0 && Matrix(indexQ + _indexDim, _hiddenSize),
            "indexer.q_layernorm.weight" or "indexer.k_layernorm.weight" => Vector(_indexDim),
            _ => true,
        };
        if (!valid) throw new InvalidDataException($"Invalid attention shape for {name}: [{string.Join(", ", shape)}].");
    }

    private void ValidateMoeShape(string name, int[] shape)
    {
        if (!name.Contains(".mlp.", StringComparison.Ordinal)) return;
        bool Matrix(int rows, int cols) => shape.Length == 2 && shape[0] == rows && shape[1] == cols;
        bool valid = name[(name.LastIndexOf(".mlp.", StringComparison.Ordinal) + 5)..] switch
        {
            "gate.weight" => _experts > 0 && Matrix(_experts, _hiddenSize),
            "experts.gate_up_proj" => _experts > 0 && _moeWidth > 0 && shape.Length == 3
                && shape[0] == _experts && shape[1] == 2L * _moeWidth && shape[2] == _hiddenSize,
            "experts.down_proj" => _experts > 0 && _moeWidth > 0 && shape.Length == 3
                && shape[0] == _experts && shape[1] == _hiddenSize && shape[2] == _moeWidth,
            "shared_expert_gate.weight" => shape.Length == 1 && shape[0] == _hiddenSize,
            "shared_expert.gate_proj.weight" or "shared_expert.up_proj.weight" => _sharedWidth > 0 && Matrix(_sharedWidth, _hiddenSize),
            "shared_expert.down_proj.weight" => _sharedWidth > 0 && Matrix(_hiddenSize, _sharedWidth),
            _ => true,
        };
        if (!valid) throw new InvalidDataException($"Invalid MoE shape for {name}: [{string.Join(", ", shape)}].");
    }

    // The forward pass reads these weights using configured dimensions.
    // Check mapped shapes before any pointer-based projection or normalization.
    private void ValidatePleShape(string name, int[] shape)
    {
        if (!name.Contains(".ple.", StringComparison.Ordinal)) return;
        bool valid = name[(name.LastIndexOf(".ple.", StringComparison.Ordinal) + 5)..] switch
        {
            "key_proj.weight" => shape.Length == 2 && shape[0] == _hcWidth && shape[1] == _hiddenSize,
            "value_proj.weight" => shape.Length == 2 && shape[0] == _hiddenSize && shape[1] == _hiddenSize,
            "norm_key.weight" or "norm_query.weight" or "norm_conv.weight" => shape.Length == 1 && shape[0] == _hcWidth,
            "conv1d.weight" => shape.Length == 2 && shape[0] == _hcWidth && shape[1] == _pleConvKernel,
            _ => true,
        };
        if (!valid) throw new InvalidDataException($"Invalid PLE shape for {name}: [{string.Join(", ", shape)}].");
    }

    private void ValidateGdnTransformShape(string name, int[] shape, Qwen4TensorTransform transform)
    {
        long valueRows = checked((long)_valueHeads * _headDim);
        long qkvRows = checked(2L * _keyHeads * _headDim + valueRows);
        bool valid = transform switch
        {
            _ when name.EndsWith(".linear_attn.norm.weight", StringComparison.Ordinal)
                => shape.Length == 1 && shape[0] == _headDim,
            Qwen4TensorTransform.ValueRows when name.EndsWith(".dt_bias", StringComparison.Ordinal)
                => shape.Length == 1 && shape[0] == _valueHeads,
            Qwen4TensorTransform.ValueRows when name.EndsWith(".in_proj_z.weight", StringComparison.Ordinal)
                => shape.Length == 2 && shape[0] == valueRows && shape[1] == _hiddenSize,
            Qwen4TensorTransform.ValueRows => shape.Length == 2 && shape[0] == _valueHeads && shape[1] == _hiddenSize,
            Qwen4TensorTransform.NegativeExp => shape.Length == 1 && shape[0] == _valueHeads,
            Qwen4TensorTransform.QkvRows => shape.Length == 2 && shape[0] == qkvRows && shape[1] == _hiddenSize,
            Qwen4TensorTransform.ConvChannels => shape.Length == 2 && shape[0] == qkvRows && shape[1] == _convKernel,
            Qwen4TensorTransform.ValueColumns => shape.Length == 2 && shape[0] == _hiddenSize && shape[1] == valueRows,
            _ => true,
        };
        if (!valid) throw new InvalidDataException($"Invalid GDN shape for {name} ({transform}).");
    }

    private static DType ParseType(string type) => type switch
    {
        "BF16" => DType.BFloat16, "F16" => DType.Float16, "F32" => DType.Float32,
        _ => throw new NotSupportedException($"Unsupported Qwen4 weight dtype {type}.")
    };

    public GgufTensorInfo? FindTensor(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _infos.TryGetValue(name, out var info) ? info : null;
    }

    public byte* GetPleRow(long row)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (row < 0 || row >= PleInfo.Dimensions[1]) throw new ArgumentOutOfRangeException(nameof(row));
        int lo = 0, hi = _pleShards.Count - 1;
        while (lo < hi) { int mid = (lo + hi) / 2; if (row < _pleShards[mid].End) hi = mid; else lo = mid + 1; }
        long start = lo == 0 ? 0 : _pleShards[lo - 1].End;
        return (byte*)_pleShards[lo].Pointer + (row - start) * PleInfo.Dimensions[0] * DTypeInfo.BytesPerBlock(PleInfo.DType);
    }

    public ReadOnlySpan<byte> GetTensorData(GgufTensorInfo tensor) =>
        new(GetTensorDataPtr(tensor), checked((int)tensor.ByteSize));

    public byte* GetTensorDataPtr(GgufTensorInfo tensor)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var binding = _bindings[tensor.Name];
        var map = binding.Map;
        if (!_loader.TryGetMappedPointer(map.Source, out byte* src, out _, out _)) throw new InvalidDataException(map.Source);
        long rowElements = 1;
        for (int i = 1; i < binding.Shape.Length; i++) rowElements = checked(rowElements * binding.Shape[i]);
        int bytes = DTypeInfo.BytesPerBlock(binding.SourceType);
        src += checked((long)map.FirstRow * rowElements * bytes);
        bool reorder = _keyHeads != _valueHeads && map.Transform is Qwen4TensorTransform.ValueRows
            or Qwen4TensorTransform.QkvRows or Qwen4TensorTransform.ValueColumns or Qwen4TensorTransform.ConvChannels
            or Qwen4TensorTransform.NegativeExp;
        bool convert = map.Transform is Qwen4TensorTransform.AddOne or Qwen4TensorTransform.NegativeExp;
        if (!reorder && !convert) return src;
        lock (_gate)
        {
            if (_copies.TryGetValue(tensor.Name, out nint cached)) return (byte*)cached;
            long count = tensor.ElementCount;
            int outBytes = convert ? 4 : bytes;
            long copyBytes = checked(count * outBytes);
            long totalCopyBytes = checked(_copyBytes + copyBytes);
            byte* dst = (byte*)NativeMemory.Alloc(checked((nuint)copyBytes));
            try
            {
                long SourceIndex(long i)
                {
                    if (!reorder) return i;
                    int per = _valueHeads / _keyHeads;
                    bool columns = map.Transform == Qwen4TensorTransform.ValueColumns;
                    long width = columns ? 1 : rowElements;
                    int dim = map.Transform == Qwen4TensorTransform.NegativeExp ? 1
                        : map.Transform == Qwen4TensorTransform.ValueRows
                            ? (binding.Shape[0] == _valueHeads ? 1 : _headDim) : _headDim;
                    long axis = columns ? i % binding.Shape[^1] : i / width;
                    long prefix = map.Transform is Qwen4TensorTransform.QkvRows or Qwen4TensorTransform.ConvChannels
                        ? 2L * _keyHeads * _headDim : 0;
                    if (axis < prefix) return i;
                    long a = axis - prefix;
                    long head = a / dim, lane = a % dim;
                    long oldHead = (head % _keyHeads) * per + head / _keyHeads;
                    long oldAxis = prefix + oldHead * dim + lane;
                    return columns ? i - axis + oldAxis : oldAxis * width + i % width;
                }
                // Head reordering preserves contiguous rows, or contiguous head lanes
                // within each row for the output projection. Copy those blocks directly.
                if (!convert && reorder)
                {
                    if (map.Transform == Qwen4TensorTransform.ValueColumns)
                    {
                        int columns = binding.Shape[^1];
                        for (long row = 0; row < count / columns; row++)
                            for (int col = 0; col < columns; col += _headDim)
                            {
                                long i = row * columns + col;
                                NativeMemory.Copy(src + SourceIndex(i) * bytes, dst + i * bytes,
                                    checked((nuint)((long)_headDim * bytes)));
                            }
                    }
                    else
                    {
                        for (long i = 0; i < count; i += rowElements)
                            NativeMemory.Copy(src + SourceIndex(i) * bytes, dst + i * bytes,
                                checked((nuint)(rowElements * bytes)));
                    }
                }
                else for (long i = 0; i < count; i++)
                {
                    long si = SourceIndex(i);
                    if (convert)
                    {
                        float value = binding.SourceType switch
                        {
                            DType.Float32 => ((float*)src)[si],
                            DType.Float16 => (float)((Half*)src)[si],
                            DType.BFloat16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)src)[si] << 16),
                            _ => throw new InvalidOperationException()
                        };
                        ((float*)dst)[i] = map.Transform == Qwen4TensorTransform.AddOne ? value + 1f : -MathF.Exp(value);
                    }
                    else if (bytes == 2) ((ushort*)dst)[i] = ((ushort*)src)[si];
                    else ((uint*)dst)[i] = ((uint*)src)[si];
                }
                _copies.Add(tensor.Name, (nint)dst);
                _copyBytes = totalCopyBytes;
                return dst;
            }
            catch { NativeMemory.Free(dst); throw; }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (nint ptr in _copies.Values) NativeMemory.Free((void*)ptr);
            _copies.Clear();
            _copyBytes = 0;
            _loader.Dispose();
        }
    }
}
