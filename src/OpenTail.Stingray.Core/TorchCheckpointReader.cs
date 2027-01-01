using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;

namespace OpenTail.Stingray.Core;

/// <summary>A tensor read from a PyTorch checkpoint, converted to F32, row-major contiguous.</summary>
public sealed record TorchTensor(int[] Shape, float[] Data);

/// <summary>
/// Reads PyTorch zip checkpoints (<c>torch.save</c> of a <c>state_dict</c>: <c>&lt;archive&gt;/data.pkl</c> plus one
/// raw little-endian storage per <c>&lt;archive&gt;/data/&lt;key&gt;</c>), e.g. BGE-M3's <c>sparse_linear.pt</c> /
/// <c>colbert_linear.pt</c> or a <c>pytorch_model.bin</c> with no safetensors conversion.
///
/// This is not a general unpickler and never executes anything: it interprets only the opcodes
/// <c>torch.save</c> emits for nested dicts of tensors, and the only callables it accepts are
/// <c>collections.OrderedDict</c>, <c>torch._utils._rebuild_parameter</c> (the tensor in it) and <c>torch._utils._rebuild_tensor_v2</c> (storages: Float/Half/BFloat16, plus Long/Int such as BatchNorm's <c>num_batches_tracked</c>, converted to float).
/// A call of anything else, and the legacy tar format, is refused with the name of what
/// was found; an object of another class is passed over without being made. Nested dicts are flattened with dotted keys.
/// </summary>
public sealed class TorchCheckpointReader : IWeightLoader
{
    private readonly string _path, _root, _prefix;
    private readonly ZipArchive _zip;
    private readonly Dictionary<string, View> _views = new(StringComparer.Ordinal);
    private (string Key, byte[] Bytes)? _last; // the storage read last, for the tensors that share one

    private TorchCheckpointReader(string path, string prefix, Stream? content = null)
    {
        _path = path;
        _prefix = prefix;
        _zip = content is null ? ZipFile.OpenRead(path) : new ZipArchive(content, ZipArchiveMode.Read);
        try
        {
            var pkl = _zip.Entries.FirstOrDefault(e => e.FullName == "data.pkl" || e.FullName.EndsWith("/data.pkl", StringComparison.Ordinal))
                ?? throw new NotSupportedException($"{path}: no data.pkl (not a PyTorch zip checkpoint; the legacy tar format isn't supported).");
            _root = pkl.FullName[..^"data.pkl".Length];
            var byteOrder = _zip.GetEntry(_root + "byteorder");
            if (byteOrder is not null)
            {
                using var r = new StreamReader(byteOrder.Open());
                string order = r.ReadToEnd().Trim();
                if (order != "little") throw new NotSupportedException($"{path}: byteorder '{order}' not supported.");
            }

            byte[] pickle;
            using (var s = pkl.Open())
            using (var ms = new MemoryStream())
            {
                s.CopyTo(ms);
                pickle = ms.ToArray();
            }
            Flatten(new Unpickler(pickle).Load(), "");
        }
        catch
        {
            _zip.Dispose();
            throw;
        }
    }

    /// <summary>Opens a checkpoint to read its tensors one at a time (<see cref="Tensor"/>), for a large file of which the numbers should not all be in memory at once.</summary>
    /// <param name="prefix">Left out of every name, and names without it do not count: <c>model.</c> for a file that keeps its weights in a dict "model" beside other things.</param>
    public static TorchCheckpointReader Open(string path, string prefix = "") => new(path, prefix);

    /// <summary>As <see cref="Open(string, string)"/> for a checkpoint inside another file, such as NVIDIA's <c>.nemo</c>. The stream must be seekable, and is closed with the reader.</summary>
    /// <param name="name">What messages call it.</param>
    public static TorchCheckpointReader Open(Stream content, string name) => new(name, "", content);

    /// <summary>Every tensor of a checkpoint.</summary>
    public static Dictionary<string, TorchTensor> Read(string path)
    {
        using var checkpoint = Open(path);
        return checkpoint._views.Keys.ToDictionary(name => name, name => checkpoint.Tensor(name), StringComparer.Ordinal);
    }

    /// <summary>The names of the tensors, with the dicts they are in joined by dots.</summary>
    public IReadOnlyCollection<string> Names => _views.Keys;

    public bool Contains(string name) => _views.ContainsKey(name);

    public void Dispose() => _zip.Dispose();

    /// <inheritdoc/>
    public float[] ReadF32(string name) => Tensor(name).Data;

    /// <summary>Never: the file is an archive, not a mapping.</summary>
    public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
    {
        (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
        return false;
    }

    /// <summary>Reads one tensor from the file.</summary>
    public TorchTensor Tensor(string name)
    {
        var (storage, offset, shape, stride) = _views.TryGetValue(name, out View? view) ? view : throw new KeyNotFoundException($"{_path}: no tensor '{name}'.");
        long values = 1, count = 1; // how many values the tensor has, and how many of the storage they are spread over
        bool inOrder = true;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            if (stride[d] < 0) throw new NotSupportedException($"_rebuild_tensor_v2: negative stride {stride[d]}.");
            inOrder &= shape[d] == 1 || stride[d] == values;
            values *= shape[d];
            count += (shape[d] - 1) * stride[d];
        }
        if (values == 0) return new TorchTensor(shape, []);

        int elemBytes = storage.Type switch
        {
            "LongStorage" => 8,
            "FloatStorage" or "IntStorage" => 4,
            "HalfStorage" or "BFloat16Storage" => 2,
            "BoolStorage" => 1,
            _ => throw new NotSupportedException($"storage type {storage.Type} not supported (Float/Half/BFloat16/Long/Int/Bool only)."),
        };
        var entry = _zip.GetEntry(_root + "data/" + storage.Key) ?? throw new InvalidDataException($"{_path}: missing storage data/{storage.Key}.");
        if (entry.Length < storage.Numel * elemBytes || (offset + count) > storage.Numel)
            throw new InvalidDataException($"storage {storage.Key}: {entry.Length} bytes, tensor needs [{offset}, {offset + count}) of {storage.Numel}.");

        var result = new float[count];
        if (storage.Type == "FloatStorage" && offset == 0 && BitConverter.IsLittleEndian)
        {
            // The common case goes straight into the result, without the file's bytes beside it.
            using var s = entry.Open();
            s.ReadExactly(MemoryMarshal.AsBytes(result.AsSpan()));
        }
        else
        {
            if (_last?.Key != storage.Key)
            {
                var bytes = new byte[entry.Length];
                using var s = entry.Open();
                s.ReadExactly(bytes);
                _last = (storage.Key, bytes);
            }
            Convert(_last!.Value.Bytes.AsSpan(checked((int)(offset * elemBytes)), checked((int)(count * elemBytes))), storage.Type, result);
        }
        return new TorchTensor(shape, inOrder ? result : InOrder(result, shape, stride, checked((int)values)));
    }

    private static void Convert(ReadOnlySpan<byte> src, string type, float[] result)
    {
        switch (type)
        {
            case "FloatStorage":
                for (int i = 0; i < result.Length; i++) result[i] = BinaryPrimitives.ReadSingleLittleEndian(src[(i * 4)..]);
                break;
            case "BoolStorage":
                for (int i = 0; i < result.Length; i++) result[i] = src[i] != 0 ? 1f : 0f;
                break;
            case "HalfStorage":
                for (int i = 0; i < result.Length; i++) result[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(src[(i * 2)..]);
                break;
            case "LongStorage":
                for (int i = 0; i < result.Length; i++) result[i] = BinaryPrimitives.ReadInt64LittleEndian(src[(i * 8)..]);
                break;
            case "IntStorage":
                for (int i = 0; i < result.Length; i++) result[i] = BinaryPrimitives.ReadInt32LittleEndian(src[(i * 4)..]);
                break;
            default:
                for (int i = 0; i < result.Length; i++)
                    result[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(src[(i * 2)..]) << 16);
                break;
        }
    }

    /// <summary>The values of a view that was saved turned or spread out (a transposed tensor, for example), in the order of its shape.</summary>
    private static float[] InOrder(float[] storage, int[] shape, long[] stride, int values)
    {
        var result = new float[values];
        var at = new int[shape.Length];
        long from = 0;
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = storage[from];
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                from += stride[d];
                if (++at[d] < shape[d]) break;
                from -= stride[d] * shape[d];
                at[d] = 0;
            }
        }
        return result;
    }

    private void Flatten(object o, string prefix)
    {
        switch (o)
        {
            case View view:
                if (prefix.StartsWith(_prefix, StringComparison.Ordinal)) _views[prefix[_prefix.Length..]] = view;
                break;
            case List<KeyValuePair<object, object>> dict:
                foreach (var (k, v) in dict)
                {
                    if (k is not string name) throw new NotSupportedException($"{_path}: non-string dict key {k}.");
                    Flatten(v, prefix.Length == 0 ? name : prefix + "." + name);
                }
                break;
            default:
                // Non-tensor leaves (ints, strings, e.g. an 'epoch' next to a 'state_dict') carry no weights.
                break;
        }
    }

    private sealed record Global(string Module, string Name);

    private sealed record StorageRef(string Type, string Key, long Numel);

    /// <summary>A tensor as the file describes it: where its values are in a storage.</summary>
    private sealed record View(StorageRef Storage, long Offset, int[] Shape, long[] Stride);

    private sealed class Mark;

    private sealed class SomeObject;

    private sealed class Unpickler(byte[] data)
    {
        private static readonly Mark s_mark = new();
        private readonly Stack<object?> _stack = new();
        private readonly Dictionary<int, object?> _memo = new();
        private int _pos;

        private byte U8() => data[_pos++];

        private int I32()
        {
            int v = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(_pos));
            _pos += 4;
            return v;
        }

        private string Utf8(int len)
        {
            string s = Encoding.UTF8.GetString(data, _pos, len);
            _pos += len;
            return s;
        }

        private string Line()
        {
            int end = Array.IndexOf(data, (byte)'\n', _pos);
            if (end < 0) throw new InvalidDataException("pickle: unterminated GLOBAL.");
            string s = Encoding.ASCII.GetString(data, _pos, end - _pos);
            _pos = end + 1;
            return s;
        }

        private List<object?> PopToMark()
        {
            var items = new List<object?>();
            while (true)
            {
                object? o = _stack.Pop();
                if (ReferenceEquals(o, s_mark)) break;
                items.Add(o);
            }
            items.Reverse();
            return items;
        }

        public object Load()
        {
            while (_pos < data.Length)
            {
                byte op = U8();
                switch (op)
                {
                    case 0x80: _pos++; break; // PROTO
                    case 0x95: _pos += 8; break; // FRAME
                    case (byte)'.': return _stack.Pop() ?? throw new InvalidDataException("pickle: STOP on None.");
                    case (byte)'(': _stack.Push(s_mark); break;
                    case (byte)')': _stack.Push(Array.Empty<object?>()); break;
                    case (byte)'}': _stack.Push(new List<KeyValuePair<object, object>>()); break;
                    case (byte)']': _stack.Push(new List<object?>()); break;
                    case (byte)'N': _stack.Push(null); break;
                    case 0x88: _stack.Push(true); break;
                    case 0x89: _stack.Push(false); break;
                    case (byte)'K': _stack.Push((long)U8()); break;
                    case (byte)'M':
                        _stack.Push((long)BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(_pos)));
                        _pos += 2;
                        break;
                    case (byte)'J': _stack.Push((long)I32()); break;
                    case 0x8a: // LONG1
                    {
                        int n = U8();
                        long v = 0;
                        for (int i = 0; i < n; i++) v |= (long)data[_pos + i] << (8 * i);
                        if (n > 0 && n < 8 && (data[_pos + n - 1] & 0x80) != 0) v -= 1L << (8 * n);
                        _pos += n;
                        _stack.Push(v);
                        break;
                    }
                    case (byte)'G':
                        _stack.Push(BinaryPrimitives.ReadDoubleBigEndian(data.AsSpan(_pos)));
                        _pos += 8;
                        break;
                    case (byte)'X': _stack.Push(Utf8(I32())); break;
                    case 0x8c: _stack.Push(Utf8(U8())); break; // SHORT_BINUNICODE
                    case (byte)'c': _stack.Push(new Global(Line(), Line())); break;
                    case 0x93: // STACK_GLOBAL
                    {
                        string name = (string)_stack.Pop()!, module = (string)_stack.Pop()!;
                        _stack.Push(new Global(module, name));
                        break;
                    }
                    case (byte)'q': _memo[U8()] = _stack.Peek(); break;
                    case (byte)'r': _memo[I32()] = _stack.Peek(); break;
                    case 0x94: _memo[_memo.Count] = _stack.Peek(); break; // MEMOIZE
                    case (byte)'h': _stack.Push(_memo[U8()]); break;
                    case (byte)'j': _stack.Push(_memo[I32()]); break;
                    case (byte)'t': _stack.Push(PopToMark().ToArray()); break;
                    case 0x85: _stack.Push(new[] { _stack.Pop() }); break;
                    case 0x86:
                    {
                        object? b = _stack.Pop(), a = _stack.Pop();
                        _stack.Push(new[] { a, b });
                        break;
                    }
                    case 0x87:
                    {
                        object? c = _stack.Pop(), b = _stack.Pop(), a = _stack.Pop();
                        _stack.Push(new[] { a, b, c });
                        break;
                    }
                    case (byte)'a':
                    {
                        object? v = _stack.Pop();
                        ((List<object?>)_stack.Peek()!).Add(v);
                        break;
                    }
                    case (byte)'e':
                    {
                        var items = PopToMark();
                        ((List<object?>)_stack.Peek()!).AddRange(items);
                        break;
                    }
                    case (byte)'s':
                    {
                        object? v = _stack.Pop(), k = _stack.Pop();
                        AsDict(_stack.Peek()).Add(new(k!, v!));
                        break;
                    }
                    case (byte)'u':
                    {
                        var items = PopToMark();
                        var dict = AsDict(_stack.Peek());
                        for (int i = 0; i + 1 < items.Count; i += 2) dict.Add(new(items[i]!, items[i + 1]!));
                        break;
                    }
                    case (byte)'Q': // BINPERSID
                        _stack.Push(PersistentLoad(_stack.Pop()));
                        break;
                    case (byte)'R':
                    {
                        var args = (object?[])_stack.Pop()!;
                        _stack.Push(Reduce(_stack.Pop(), args));
                        break;
                    }
                    case 0x81: // NEWOBJ: an object of some class, such as the settings that XTTS keeps beside its weights. Nothing is created or called; it stands for something without weights.
                        _stack.Pop();
                        _stack.Pop();
                        _stack.Push(new SomeObject());
                        break;
                    case (byte)'b': // BUILD: the state of an OrderedDict (e.g. _metadata) or of such an object — no weights, ignore
                        _stack.Pop();
                        break;
                    default:
                        throw new NotSupportedException($"pickle opcode 0x{op:x2} at {_pos - 1} is not supported by this state_dict reader.");
                }
            }
            throw new InvalidDataException("pickle: no STOP.");
        }

        private static List<KeyValuePair<object, object>> AsDict(object? o) =>
            o as List<KeyValuePair<object, object>> ?? throw new NotSupportedException($"pickle: SETITEM(S) on {o?.GetType().Name}.");

        private static object PersistentLoad(object? pid)
        {
            // ('storage', <Global torch.HalfStorage>, key, location, numel)
            if (pid is object?[] { Length: 5 } t && t[0] is "storage" && t[1] is Global g && t[2] is string key && t[4] is long numel)
                return new StorageRef(g.Name, key, numel);
            throw new NotSupportedException("pickle: unsupported persistent id (expected a torch storage).");
        }

        private object Reduce(object? callable, object?[] args)
        {
            if (callable is not Global g) throw new NotSupportedException("pickle: REDUCE on a non-global.");
            switch (g.Module, g.Name)
            {
                case ("collections", "OrderedDict"):
                    return new List<KeyValuePair<object, object>>();
                case ("torch._utils", "_rebuild_tensor_v2"):
                    return RebuildTensor(args);
                case ("torch._utils", "_rebuild_parameter"): // (data, requires_grad, backward_hooks): the tensor, marked as one to train
                    return args is [View data, ..] ? data : throw new NotSupportedException("_rebuild_parameter: its first argument is not a tensor.");
                default:
                    throw new NotSupportedException($"pickle: refusing to call {g.Module}.{g.Name} (only OrderedDict, _rebuild_tensor_v2 and _rebuild_parameter are allowed).");
            }
        }

        private static View RebuildTensor(object?[] args)
        {
            // _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks[, metadata])
            var storage = args[0] as StorageRef ?? throw new NotSupportedException("_rebuild_tensor_v2: first arg is not a storage.");
            return new View(storage, (long)args[1]!,
                ((object?[])args[2]!).Select(x => checked((int)(long)x!)).ToArray(),
                ((object?[])args[3]!).Select(x => (long)x!).ToArray());
        }
    }
}
