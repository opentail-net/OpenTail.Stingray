using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;
using System.Runtime.InteropServices;

namespace OpenTail.Stingray.Engine;

/// <summary>Vulkan GDN scan with host-visible sequence state for Qwen4.</summary>
internal sealed class Qwen4VulkanGdn(VulkanBackend gpu, bool cacheStates = false) : IDisposable
{
    private readonly Dictionary<string, Tensor> _buffers = [];
    private readonly Lock _gate = new();
    private bool _disposed;
    internal int ScanCalls { get; private set; }
    internal int PrepareCalls { get; private set; }
    internal int StateUploads { get; private set; }
    private const long StateBudget = 256L * 1024 * 1024;
    private sealed class StateEntry(Tensor tensor, int size)
    {
        public readonly Tensor Tensor = tensor;
        public readonly float[] Mirror = new float[size];
        public bool Valid;
    }
    private readonly Dictionary<int, LinkedListNode<(int Layer, StateEntry Entry)>> _states = [];
    private readonly LinkedList<(int Layer, StateEntry Entry)> _stateLru = new();
    private long _stateBytes;

    // Host snapshots and CPU fallbacks can replace state at any time. Compare the
    // exact host bits with the last downloaded state before reusing the device copy.
    private Tensor PrepareState(Span<float> state, int layer, out StateEntry? entry)
    {
        entry = null;
        long bytes = (long)state.Length * sizeof(float);
        if (!cacheStates || layer < 0 || bytes > StateBudget)
        {
            var scratch = Buffer("state", state.Length);
            gpu.UploadInto(scratch, state);
            StateUploads++;
            return scratch;
        }
        if (_states.TryGetValue(layer, out var node) && node.Value.Entry.Mirror.Length != state.Length)
        {
            _states.Remove(layer); _stateLru.Remove(node);
            _stateBytes -= (long)node.Value.Entry.Mirror.Length * sizeof(float);
            gpu.Free(node.Value.Entry.Tensor);
            node = null;
        }
        if (node is null)
        {
            while (_stateBytes + bytes > StateBudget && _stateLru.Last is { } last)
            {
                _states.Remove(last.Value.Layer); _stateLru.RemoveLast();
                _stateBytes -= (long)last.Value.Entry.Mirror.Length * sizeof(float);
                gpu.Free(last.Value.Entry.Tensor);
            }
            entry = new StateEntry(gpu.Allocate(TensorShape.D1(state.Length), exact: true), state.Length);
            node = _stateLru.AddFirst((layer, entry));
            _states.Add(layer, node);
            _stateBytes += bytes;
        }
        else
        {
            _stateLru.Remove(node); _stateLru.AddFirst(node);
            entry = node.Value.Entry;
        }
        if (!entry.Valid || !MemoryMarshal.Cast<float, int>(state).SequenceEqual(MemoryMarshal.Cast<float, int>(entry.Mirror.AsSpan())))
        {
            gpu.UploadInto(entry.Tensor, state);
            StateUploads++;
        }
        entry.Valid = false;
        return entry.Tensor;
    }

    private static void RememberState(Span<float> state, StateEntry? entry)
    {
        if (entry is null) return;
        state.CopyTo(entry.Mirror);
        entry.Valid = true;
    }

    private Tensor Buffer(string key, int count)
    {
        if (_buffers.TryGetValue(key, out var tensor))
        {
            if (tensor.ElementCount >= count) return tensor;
            gpu.Free(tensor);
            _buffers.Remove(key);
        }
        tensor = gpu.Allocate(TensorShape.D1(count), exact: true);
        _buffers.Add(key, tensor);
        return tensor;
    }

    /// <summary>Runs causal convolution, activation, head normalization and recurrence without a host round trip between stages.</summary>
    public bool TryPrepareScan(ReadOnlySpan<float> raw, Span<float> history, ReadOnlySpan<float> conv,
        ReadOnlySpan<float> alpha, ReadOnlySpan<float> beta, ReadOnlySpan<float> a, ReadOnlySpan<float> dt,
        ReadOnlySpan<float> norm, ReadOnlySpan<float> z, Span<float> state, Span<float> output,
        int tokens, int groups, int heads, int dim, int kernel, float eps, int stateLayer = -1)
    {
        if (dim != 128 || tokens < 1 || groups < 1 || heads < 1 || heads % groups != 0 || kernel < 1) return false;
        int channels = checked((2 * groups + heads) * dim), width = checked(heads * dim);
        int size = checked(tokens * width), retained = kernel - 1, gates = checked(tokens * heads);
        if (raw.Length < checked(tokens * channels) || history.Length < checked(retained * channels)
            || conv.Length < checked(kernel * channels) || alpha.Length < gates || beta.Length < gates
            || a.Length < heads || dt.Length < heads || norm.Length < dim || z.Length < size
            || state.Length < checked(width * dim) || output.Length < size) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Tensor Upload(string key, ReadOnlySpan<float> data)
            {
                var tensor = Buffer(key, Math.Max(1, data.Length));
                if (!data.IsEmpty) gpu.UploadInto(tensor, data);
                return tensor;
            }
            var rawT = Upload("raw", raw[..(tokens * channels)]);
            var histT = Upload("convHistory", history[..(retained * channels)]);
            var convT = Upload("convWeight", conv[..(kernel * channels)]);
            var qt = Buffer("q", size); var kt = Buffer("k", size); var vt = Buffer("v", size);
            gpu.Qwen4GdnPrepare(rawT, histT, convT, qt, kt, vt, groups, heads, kernel, tokens, eps);
            var st = PrepareState(state[..(width * dim)], stateLayer, out var cachedState);
            var at = Upload("alpha", alpha[..gates]); var bt = Upload("beta", beta[..gates]);
            var aa = Upload("a", a[..heads]); var dd = Upload("dt", dt[..heads]); var nw = Upload("norm", norm[..dim]);
            var zz = Upload("z", z[..size]); var dst = Buffer("output", size);
            gpu.GdnRecurrenceScan(st, qt, kt, vt, at, bt, aa, dd, nw, zz, dst,
                heads, dim, eps, width, width, width, 0, width, width, tokens, sigmoidGate: true);
            gpu.Download(dst, output[..size]); gpu.Download(st, state[..(width * dim)]);
            RememberState(state[..(width * dim)], cachedState);
            if (retained > 0)
            {
                if (tokens >= retained) raw.Slice((tokens - retained) * channels, retained * channels).CopyTo(history);
                else
                {
                    history.Slice(tokens * channels, (retained - tokens) * channels).CopyTo(history);
                    raw[..(tokens * channels)].CopyTo(history.Slice((retained - tokens) * channels));
                }
            }
            PrepareCalls++; ScanCalls++;
            return true;
        }
    }

    public bool TryScan(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        ReadOnlySpan<float> alpha, ReadOnlySpan<float> beta, ReadOnlySpan<float> a,
        ReadOnlySpan<float> dt, ReadOnlySpan<float> norm, ReadOnlySpan<float> z,
        Span<float> state, Span<float> output, int tokens, int heads, int dim, float eps, int stateLayer = -1)
    {
        if (dim != 128 || tokens < 1 || heads < 1) return false;
        int width = checked(heads * dim), size = checked(tokens * width), gates = checked(tokens * heads);
        if (q.Length < size || k.Length < size || v.Length < size || z.Length < size || output.Length < size
            || alpha.Length < gates || beta.Length < gates || a.Length < heads || dt.Length < heads
            || norm.Length < dim || state.Length < checked(width * dim)) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Tensor Upload(string key, ReadOnlySpan<float> data)
            {
                var t = Buffer(key, data.Length);
                gpu.UploadInto(t, data);
                return t;
            }
            var st = PrepareState(state[..(width * dim)], stateLayer, out var cachedState);
            var qt = Upload("q", q[..size]); var kt = Upload("k", k[..size]); var vt = Upload("v", v[..size]);
            var at = Upload("alpha", alpha[..gates]); var bt = Upload("beta", beta[..gates]);
            var aa = Upload("a", a[..heads]); var dd = Upload("dt", dt[..heads]); var nw = Upload("norm", norm[..dim]);
            var zz = Upload("z", z[..size]); var dst = Buffer("output", size);
            gpu.GdnRecurrenceScan(st, qt, kt, vt, at, bt, aa, dd, nw, zz, dst,
                heads, dim, eps, width, width, width, 0, width, width, tokens, sigmoidGate: true);
            gpu.Download(dst, output[..size]);
            gpu.Download(st, state[..(width * dim)]);
            RememberState(state[..(width * dim)], cachedState);
            ScanCalls++;
            return true;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var tensor in _buffers.Values) gpu.Free(tensor);
            _buffers.Clear();
            foreach (var node in _stateLru) gpu.Free(node.Entry.Tensor);
            _stateLru.Clear(); _states.Clear(); _stateBytes = 0;
        }
    }
}
