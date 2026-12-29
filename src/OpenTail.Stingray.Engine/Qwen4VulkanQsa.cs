using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Engine;

/// <summary>Runs QSA attention over the selected cache rows using the Vulkan attention kernel.</summary>
internal sealed class Qwen4VulkanQsa(VulkanBackend gpu, bool scoreIndexer = false) : IDisposable
{
    private Tensor? _q, _k, _v, _out;
    private Tensor? _batchQ, _batchK, _batchV, _batchOut, _selectionDevice;
    private Tensor? _indexQ, _indexK, _indexScores;
    private float[] _keys = [], _values = [];
    private float[] _queries = [], _outputs = [];
    private int[] _selection = [];
    private readonly Lock _gate = new();
    private bool _disposed;
    internal int Calls { get; private set; }
    internal int BatchCalls { get; private set; }
    internal int IndexerCalls { get; private set; }
    internal bool ScoreIndexer => scoreIndexer;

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
            if (_keys.Length < kSize) { _keys = new float[kSize]; _values = new float[kSize]; }
            for (int t = 0; t < tokens; t++)
                queries[first + t]!.AsSpan(0, qWidth).CopyTo(_queries.AsSpan(t * qWidth, qWidth));
            for (int p = 0; p < maxPools; p++)
                keys[p].AsSpan(0, dim).CopyTo(_keys.AsSpan(p * dim, dim));
            int size = checked(tokens * maxPools);
            var qt = Ensure(ref _indexQ, qSize); var kt = Ensure(ref _indexK, kSize);
            var st = Ensure(ref _indexScores, size);
            gpu.UploadInto(qt, _queries.AsSpan(0, qSize)); gpu.UploadInto(kt, _keys.AsSpan(0, kSize));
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
        List<float[]> keys, List<float[]> values, int heads, int kvHeads, int dim, Span<float> output)
    {
        if (tokens is < 1 or > 16 || dim is < 1 or > 256 || heads < 1 || kvHeads < 1 || heads % kvHeads != 0
            || first < 0 || first + tokens > queries.Length || first + tokens > masks.Length || first + tokens > counts.Length)
            return false;
        int width = checked(heads * dim), kvWidth = checked(kvHeads * dim);
        if (output.Length < (long)tokens * width) return false;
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
            for (int k = 0; k < maxCount; k++)
            {
                keys[k].AsSpan(0, kvWidth).CopyTo(_keys.AsSpan(k * kvWidth, kvWidth));
                values[k].AsSpan(0, kvWidth).CopyTo(_values.AsSpan(k * kvWidth, kvWidth));
            }
            var qt = Ensure(ref _batchQ, qSize); var kt = Ensure(ref _batchK, cacheSize);
            var vt = Ensure(ref _batchV, cacheSize); var ot = Ensure(ref _batchOut, qSize);
            var st = Ensure(ref _selectionDevice, selectionSize);
            gpu.UploadInto(qt, _queries.AsSpan(0, qSize));
            gpu.UploadInto(kt, _keys.AsSpan(0, cacheSize));
            gpu.UploadInto(vt, _values.AsSpan(0, cacheSize));
            gpu.UploadInto(st, MemoryMarshal.Cast<int, float>(_selection.AsSpan(0, selectionSize)));
            gpu.Qwen4SelectedGqaBatch(ot, qt, kt, vt, st, heads, kvHeads, dim, tokens);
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
            foreach (var t in new[] { _q, _k, _v, _out, _batchQ, _batchK, _batchV, _batchOut, _selectionDevice,
                _indexQ, _indexK, _indexScores }) if (t != null) gpu.Free(t);
            _q = _k = _v = _out = null;
            _batchQ = _batchK = _batchV = _batchOut = _selectionDevice = null;
            _indexQ = _indexK = _indexScores = null;
            _keys = _values = [];
            _queries = _outputs = [];
            _selection = [];
        }
    }
}
