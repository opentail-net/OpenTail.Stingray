using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Engine;

/// <summary>Runs QSA attention over the selected cache rows using the Vulkan attention kernel.</summary>
internal sealed class Qwen4VulkanQsa(VulkanBackend gpu, bool scoreIndexer = false, bool cacheKv = false) : IDisposable
{
    private Tensor? _q, _k, _v, _out;
    private Tensor? _batchQ, _batchK, _batchV, _batchOut, _selectionDevice, _batchGate;
    private Tensor? _indexQ, _indexK, _indexScores;
    private float[] _keys = [], _values = [];
    private float[] _queries = [], _outputs = [], _gates = [];
    private int[] _selection = [];
    private const long KvCacheBudget = 512L * 1024 * 1024;
    private sealed class KvEntry(Tensor key, Tensor value, int capacity, int width, long bytes)
    {
        public readonly Tensor Key = key, Value = value;
        public readonly int Capacity = capacity, Width = width;
        public readonly long Bytes = bytes;
        public int Count;
        public float[]? LastKey, LastValue;
    }
    private readonly Dictionary<List<float[]>, LinkedListNode<(List<float[]> Rows, KvEntry Entry)>> _kvEntries = [];
    private readonly LinkedList<(List<float[]> Rows, KvEntry Entry)> _kvLru = new();
    private long _kvBytes;
    internal long KvRowsUploaded { get; private set; }
    private const long IndexCacheBudget = 64L * 1024 * 1024;
    private sealed class IndexEntry(Tensor tensor, int capacity, int width)
    {
        public readonly Tensor Tensor = tensor;
        public readonly int Capacity = capacity, Width = width;
        public int Count;
        public float[]? Last;
    }
    private readonly Dictionary<List<float[]>, LinkedListNode<(List<float[]> Rows, IndexEntry Entry)>> _indexEntries = [];
    private readonly LinkedList<(List<float[]> Rows, IndexEntry Entry)> _indexLru = new();
    private long _indexBytes;
    internal long IndexRowsUploaded { get; private set; }
    private readonly Lock _gate = new();
    private bool _disposed;
    internal int Calls { get; private set; }
    internal int BatchCalls { get; private set; }
    internal int IndexerCalls { get; private set; }
    internal bool ScoreIndexer => scoreIndexer;

    private bool TryCachedIndexKeys(List<float[]> keys, int count, int width, out Tensor tensor)
    {
        tensor = null!;
        if (!cacheKv || (long)count * width * sizeof(float) > IndexCacheBudget) return false;
        if (_indexEntries.TryGetValue(keys, out var found) && (found.Value.Entry.Width != width || found.Value.Entry.Capacity < count))
        {
            // Use the old width when accounting for a changed shape.
            var old = found.Value.Entry;
            _indexEntries.Remove(keys); _indexLru.Remove(found);
            _indexBytes -= (long)old.Capacity * old.Width * sizeof(float);
            gpu.Free(old.Tensor);
            found = null;
        }
        if (found is null)
        {
            int max = (int)(IndexCacheBudget / (sizeof(float) * (long)width));
            int capacity = Math.Min(16, max);
            while (capacity < count) capacity = (int)Math.Min(max, 2L * capacity);
            long bytes = (long)capacity * width * sizeof(float);
            while (_indexBytes + bytes > IndexCacheBudget && _indexLru.Last is { } last)
            {
                var old = last.Value.Entry;
                _indexEntries.Remove(last.Value.Rows); _indexLru.RemoveLast();
                _indexBytes -= (long)old.Capacity * old.Width * sizeof(float);
                gpu.Free(old.Tensor);
            }
            var entry = new IndexEntry(gpu.Allocate(TensorShape.D1(checked(capacity * width)), exact: true), capacity, width);
            found = _indexLru.AddFirst((keys, entry));
            _indexEntries.Add(keys, found); _indexBytes += bytes;
        }
        else { _indexLru.Remove(found); _indexLru.AddFirst(found); }
        var e = found.Value.Entry;
        if (count < e.Count || (e.Count > 0 && !ReferenceEquals(keys[e.Count - 1], e.Last))) e.Count = 0;
        int added = count - e.Count;
        if (added > 0)
        {
            int size = checked(added * width);
            if (_keys.Length < size) { _keys = new float[size]; _values = new float[size]; }
            for (int i = 0; i < added; i++)
                keys[e.Count + i].AsSpan(0, width).CopyTo(_keys.AsSpan(i * width, width));
            gpu.UploadInto(e.Tensor, _keys.AsSpan(0, size), checked(e.Count * width));
            IndexRowsUploaded += added;
            e.Count = count; e.Last = keys[count - 1];
        }
        tensor = e.Tensor;
        return true;
    }

    // QSA rows are append-only. A changed final row or a shorter sequence invalidates the upload.
    private bool TryCachedKv(List<float[]> keys, List<float[]> values, int count, int width,
        out Tensor key, out Tensor value)
    {
        key = value = null!;
        if (!cacheKv) return false;
        int maxRows = (int)Math.Min(16 * 1024 * 1024L / width, KvCacheBudget / (8L * width));
        if (count > maxRows) return false;
        void Remove(LinkedListNode<(List<float[]> Rows, KvEntry Entry)> node)
        {
            _kvEntries.Remove(node.Value.Rows);
            _kvLru.Remove(node);
            var e = node.Value.Entry;
            _kvBytes -= e.Bytes;
            gpu.Free(e.Key); gpu.Free(e.Value);
        }
        if (_kvEntries.TryGetValue(keys, out var found) && (found.Value.Entry.Width != width || found.Value.Entry.Capacity < count))
        {
            Remove(found);
            found = null;
        }
        if (found is null)
        {
            int capacity = Math.Min(16, maxRows);
            while (capacity < count) capacity = (int)Math.Min(maxRows, 2L * capacity);
            long bytes = 8L * capacity * width;
            while (_kvBytes + bytes > KvCacheBudget && _kvLru.Last is { } last) Remove(last);
            Tensor kt = gpu.Allocate(TensorShape.D1(checked(capacity * width)), exact: true);
            Tensor vt;
            try { vt = gpu.Allocate(TensorShape.D1(checked(capacity * width)), exact: true); }
            catch { gpu.Free(kt); throw; }
            var entry = new KvEntry(kt, vt, capacity, width, bytes);
            found = _kvLru.AddFirst((keys, entry));
            _kvEntries.Add(keys, found);
            _kvBytes += bytes;
        }
        else
        {
            _kvLru.Remove(found);
            _kvLru.AddFirst(found);
        }
        var e = found.Value.Entry;
        if (count < e.Count || (e.Count > 0 &&
            (!ReferenceEquals(keys[e.Count - 1], e.LastKey) || !ReferenceEquals(values[e.Count - 1], e.LastValue))))
            e.Count = 0;
        int added = count - e.Count;
        if (added > 0)
        {
            int size = checked(added * width);
            if (_keys.Length < size) { _keys = new float[size]; _values = new float[size]; }
            for (int i = 0; i < added; i++)
            {
                keys[e.Count + i].AsSpan(0, width).CopyTo(_keys.AsSpan(i * width, width));
                values[e.Count + i].AsSpan(0, width).CopyTo(_values.AsSpan(i * width, width));
            }
            gpu.UploadInto(e.Key, _keys.AsSpan(0, size), checked(e.Count * width));
            gpu.UploadInto(e.Value, _values.AsSpan(0, size), checked(e.Count * width));
            KvRowsUploaded += added;
            e.Count = count;
            e.LastKey = keys[count - 1]; e.LastValue = values[count - 1];
        }
        key = e.Key; value = e.Value;
        return true;
    }

    /// <summary>Scores a bounded tile of indexer queries. Selection and tie handling remain on the CPU.</summary>
    public bool TryScoreBatch(float[]?[] queries, int[] pools, int first, int tokens,
        List<float[]> keys, int heads, int dim, out float[] scores, out int stride)
    {
        scores = [];
        stride = 0;
        if (!scoreIndexer || tokens is < 1 or > 16 || heads < 1 || dim < 1 || first < 0
            || first + tokens > queries.Length || first + tokens > pools.Length) return false;
        int maxPools = 0;
        for (int t = first; t < first + tokens; t++)
        {
            if (queries[t] is not { } q || q.Length < (long)heads * dim || pools[t] < 1 || pools[t] > keys.Count)
                return false;
            maxPools = Math.Max(maxPools, pools[t]);
        }
        if ((long)maxPools * dim > 4 * 1024 * 1024 || (long)maxPools * tokens > 1024 * 1024) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Tensor Ensure(ref Tensor? tensor, int n)
            {
                if (tensor != null && tensor.ElementCount >= n) return tensor;
                if (tensor != null) gpu.Free(tensor);
                return tensor = gpu.Allocate(TensorShape.D1(n), exact: true);
            }
            int qWidth = checked(heads * dim), qSize = checked(tokens * qWidth), kSize = checked(maxPools * dim);
            if (_queries.Length < qSize) { _queries = new float[qSize]; _outputs = new float[qSize]; }
            for (int t = 0; t < tokens; t++)
                queries[first + t]!.AsSpan(0, qWidth).CopyTo(_queries.AsSpan(t * qWidth, qWidth));
            int size = checked(tokens * maxPools);
            Tensor kt;
            if (!TryCachedIndexKeys(keys, maxPools, dim, out kt))
            {
                if (_keys.Length < kSize) { _keys = new float[kSize]; _values = new float[kSize]; }
                for (int p = 0; p < maxPools; p++)
                    keys[p].AsSpan(0, dim).CopyTo(_keys.AsSpan(p * dim, dim));
                kt = Ensure(ref _indexK, kSize);
                gpu.UploadInto(kt, _keys.AsSpan(0, kSize));
            }
            var qt = Ensure(ref _indexQ, qSize);
            var st = Ensure(ref _indexScores, size);
            gpu.UploadInto(qt, _queries.AsSpan(0, qSize));
            gpu.Qwen4IndexerScores(st, qt, kt, heads, dim, maxPools, tokens);
            scores = new float[size];
            gpu.Download(st, scores);
            stride = maxPools;
            IndexerCalls++;
            return true;
        }
    }

    /// <summary>Runs a bounded tile of prefill queries against one shared cache upload.</summary>
    public bool TryAttendBatch(float[][] queries, bool[]?[] masks, int[] counts, int first, int tokens,
        List<float[]> keys, List<float[]> values, int heads, int kvHeads, int dim, Span<float> output, float[][]? gates = null)
    {
        if (tokens is < 1 or > 16 || dim is < 1 or > 256 || heads < 1 || kvHeads < 1 || heads % kvHeads != 0
            || first < 0 || first + tokens > queries.Length || first + tokens > masks.Length || first + tokens > counts.Length)
            return false;
        int width = checked(heads * dim), kvWidth = checked(kvHeads * dim);
        if (output.Length < (long)tokens * width) return false;
        if (gates != null && (first + tokens > gates.Length || Enumerable.Range(first, tokens).Any(t => gates[t] is null || gates[t].Length < width))) return false;
        int maxCount = 0;
        long selectedCount = 0;
        for (int t = first; t < first + tokens; t++)
        {
            int count = counts[t];
            if (count < 1 || count > keys.Count || count > values.Count || queries[t].Length < width
                || (masks[t] is { } mask && mask.Length < count)) return false;
            maxCount = Math.Max(maxCount, count);
            if (masks[t] is not { } selected) selectedCount += count;
            else for (int k = 0; k < count; k++) if (selected[k]) selectedCount++;
        }
        if ((long)maxCount * kvWidth > 16 * 1024 * 1024 || selectedCount > 4 * 1024 * 1024 || selectedCount == 0)
            return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Tensor Ensure(ref Tensor? tensor, int n)
            {
                if (tensor != null && tensor.ElementCount >= n) return tensor;
                if (tensor != null) gpu.Free(tensor);
                return tensor = gpu.Allocate(TensorShape.D1(n), exact: true);
            }
            int cacheSize = checked(maxCount * kvWidth), qSize = checked(tokens * width);
            int selectionSize = checked(2 * tokens + (int)selectedCount);
            if (_keys.Length < cacheSize) { _keys = new float[cacheSize]; _values = new float[cacheSize]; }
            if (_queries.Length < qSize) { _queries = new float[qSize]; _outputs = new float[qSize]; }
            if (_selection.Length < selectionSize) _selection = new int[selectionSize];
            int at = 2 * tokens;
            for (int t = 0; t < tokens; t++)
            {
                int src = first + t, start = at;
                queries[src].AsSpan(0, width).CopyTo(_queries.AsSpan(t * width, width));
                for (int k = 0; k < counts[src]; k++)
                    if (masks[src] is null || masks[src]![k]) _selection[at++] = k;
                if (at == start) return false;
                _selection[t] = start;
                _selection[tokens + t] = at - start;
            }
            Tensor kt, vt;
            if (!TryCachedKv(keys, values, maxCount, kvWidth, out kt, out vt))
            {
                for (int k = 0; k < maxCount; k++)
                {
                    keys[k].AsSpan(0, kvWidth).CopyTo(_keys.AsSpan(k * kvWidth, kvWidth));
                    values[k].AsSpan(0, kvWidth).CopyTo(_values.AsSpan(k * kvWidth, kvWidth));
                }
                kt = Ensure(ref _batchK, cacheSize); vt = Ensure(ref _batchV, cacheSize);
                gpu.UploadInto(kt, _keys.AsSpan(0, cacheSize));
                gpu.UploadInto(vt, _values.AsSpan(0, cacheSize));
            }
            var qt = Ensure(ref _batchQ, qSize); var ot = Ensure(ref _batchOut, qSize);
            var st = Ensure(ref _selectionDevice, selectionSize);
            gpu.UploadInto(qt, _queries.AsSpan(0, qSize));
            gpu.UploadInto(st, MemoryMarshal.Cast<int, float>(_selection.AsSpan(0, selectionSize)));
            Tensor? gate = null;
            if (gates != null)
            {
                if (_gates.Length < qSize) _gates = new float[qSize];
                for (int t = 0; t < tokens; t++)
                    gates[first + t].AsSpan(0, width).CopyTo(_gates.AsSpan(t * width, width));
                gate = Ensure(ref _batchGate, qSize);
                gpu.UploadInto(gate, _gates.AsSpan(0, qSize));
            }
            gpu.Qwen4SelectedGqaBatch(ot, qt, kt, vt, st, heads, kvHeads, dim, tokens, gate);
            gpu.Download(ot, _outputs.AsSpan(0, qSize));
            _outputs.AsSpan(0, qSize).CopyTo(output);
            BatchCalls++;
            return true;
        }
    }

    public bool TryAttend(ReadOnlySpan<float> query, List<float[]> keys, List<float[]> values,
        bool[]? selected, int count, int heads, int kvHeads, int dim, Span<float> output)
    {
        if (dim < 1 || dim > 256 || heads < 1 || kvHeads < 1 || heads % kvHeads != 0 || count < 1
            || count > keys.Count || count > values.Count || (selected != null && selected.Length < count)) return false;
        int width = checked(heads * dim);
        if (query.Length < width || output.Length < width) return false;
        if (cacheKv && TryAttendBatch([query[..width].ToArray()], [selected], [count], 0, 1,
            keys, values, heads, kvHeads, dim, output)) return true;
        int picked = 0;
        for (int t = 0; t < count; t++) if (selected is null || selected[t]) picked++;
        // Bound the compact selected cache. Long contexts retain the CPU implementation.
        int kvWidth = checked(kvHeads * dim);
        if (picked == 0 || (long)picked * kvWidth > 16 * 1024 * 1024) return false;
        int size = checked(picked * kvWidth);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Tensor Ensure(ref Tensor? tensor, int n)
            {
                if (tensor != null && tensor.ElementCount >= n) return tensor;
                if (tensor != null) gpu.Free(tensor);
                return tensor = gpu.Allocate(TensorShape.D1(n), exact: true);
            }
            var qt = Ensure(ref _q, width); var kt = Ensure(ref _k, size);
            var vt = Ensure(ref _v, size); var ot = Ensure(ref _out, width);
            if (_keys.Length < size) { _keys = new float[size]; _values = new float[size]; }
            int at = 0;
            for (int t = 0; t < count; t++)
            {
                if (selected != null && !selected[t]) continue;
                keys[t].AsSpan(0, kvWidth).CopyTo(_keys.AsSpan(at * kvWidth, kvWidth));
                values[t].AsSpan(0, kvWidth).CopyTo(_values.AsSpan(at * kvWidth, kvWidth));
                at++;
            }
            gpu.UploadInto(qt, query[..width]);
            gpu.UploadInto(kt, _keys.AsSpan(0, size)); gpu.UploadInto(vt, _values.AsSpan(0, size));
            gpu.Qwen4SelectedGqa(ot, qt, kt, vt, heads, kvHeads, dim, picked);
            gpu.Download(ot, output[..width]);
            Calls++;
            return true;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var t in new[] { _q, _k, _v, _out, _batchQ, _batchK, _batchV, _batchOut, _selectionDevice, _batchGate,
                _indexQ, _indexK, _indexScores }) if (t != null) gpu.Free(t);
            foreach (var entry in _kvLru) { gpu.Free(entry.Entry.Key); gpu.Free(entry.Entry.Value); }
            _kvLru.Clear(); _kvEntries.Clear(); _kvBytes = 0;
            foreach (var entry in _indexLru) gpu.Free(entry.Entry.Tensor);
            _indexLru.Clear(); _indexEntries.Clear(); _indexBytes = 0;
            _q = _k = _v = _out = null;
            _batchQ = _batchK = _batchV = _batchOut = _selectionDevice = _batchGate = null;
            _indexQ = _indexK = _indexScores = null;
            _keys = _values = [];
            _queries = _outputs = _gates = [];
            _selection = [];
        }
    }
}
