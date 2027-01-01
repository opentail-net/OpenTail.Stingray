using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Qwen4 PLE projections and gated dilated convolution on Vulkan.</summary>
internal sealed class Qwen4VulkanPle(VulkanBackend gpu) : IDisposable
{
    private readonly Qwen4VulkanMixers _projections = new(gpu, 512L * 1024 * 1024, shareProjectionScratch: true, profileName: "ple");
    private readonly Dictionary<string, Tensor> _buffers = [];
    private readonly Lock _gate = new();
    private float[] _norms = [], _next = [];
    private bool _disposed;
    internal int StepCalls { get; private set; }
    internal int BatchCalls { get; private set; }
    internal int ProjectionCalls { get; private set; }

    public bool Project(Qwen4ExpTensorRef weight, ReadOnlySpan<float> input, Span<float> output)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_projections.TryProject(weight, input, output)) return false;
            ProjectionCalls++;
            return true;
        }
    }

    public bool ProjectBatch(Qwen4ExpTensorRef weight, float[] input, float[] output, int tokens, int cols, int rows)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_projections.TryProjectBatch(weight, input, output, tokens, cols, rows)) return false;
            ProjectionCalls++;
            return true;
        }
    }

    public bool ProjectPair(Qwen4ExpTensorRef key, Qwen4ExpTensorRef value, ReadOnlySpan<float> input,
        Span<float> keys, Span<float> values)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_projections.TryProjectPair(key, value, input, keys, values)) return false;
            ProjectionCalls += 2;
            return true;
        }
    }

    public bool ProjectPairBatch(Qwen4ExpTensorRef key, Qwen4ExpTensorRef value, float[] input,
        float[] keys, float[] values, int tokens, int cols, int keyRows, int valueRows)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_projections.TryProjectPairBatch(key, value, input, keys, values, tokens, cols, keyRows, valueRows)) return false;
            ProjectionCalls += 2;
            return true;
        }
    }

    private Tensor Buffer(string name, int size)
    {
        if (_buffers.TryGetValue(name, out var t))
        {
            if (t.ElementCount >= size) return t;
            gpu.Free(t);
            _buffers.Remove(name);
        }
        t = gpu.Allocate(TensorShape.D1(size), exact: true);
        _buffers.Add(name, t);
        return t;
    }

    public bool TryStep(ReadOnlySpan<float> key, Span<float> residual, ReadOnlySpan<float> value,
        ReadOnlySpan<float> normKey, ReadOnlySpan<float> normQuery, ReadOnlySpan<float> normConv,
        Span<float> history, ReadOnlySpan<float> conv, int width, int hc, int kernel, int dilation, int slots, float eps)
    {
        if (width < 1 || hc < 1 || kernel < 1 || dilation < 1 || slots < (kernel - 1) * dilation + 1) return false;
        int full = checked(width * hc);
        if (key.Length < full || residual.Length < full || value.Length < width || normKey.Length < full
            || normQuery.Length < full || normConv.Length < full || history.Length < checked(full * slots)
            || conv.Length < checked(full * kernel)) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_norms.Length < 3 * full) _norms = new float[3 * full];
            if (_next.Length < full) _next = new float[full];
            normKey[..full].CopyTo(_norms); normQuery[..full].CopyTo(_norms.AsSpan(full));
            normConv[..full].CopyTo(_norms.AsSpan(2 * full));
            Tensor Upload(string name, ReadOnlySpan<float> data)
            {
                var tensor = Buffer(name, data.Length);
                gpu.UploadInto(tensor, data);
                return tensor;
            }
            var kt = Upload("key", key[..full]); var rt = Upload("res", residual[..full]);
            var vt = Upload("value", value[..width]); var nt = Upload("norm", _norms.AsSpan(0, 3 * full));
            var ht = Upload("history", history[..(full * slots)]); var ct = Upload("conv", conv[..(full * kernel)]);
            var next = Buffer("next", full);
            gpu.Qwen4PleStep(kt, rt, vt, nt, ht, ct, next, width, hc, kernel, dilation, slots, eps);
            gpu.Download(rt, residual[..full]); gpu.Download(next, _next.AsSpan(0, full));
            history.Slice(full, (slots - 1) * full).CopyTo(history);
            _next.AsSpan(0, full).CopyTo(history.Slice((slots - 1) * full));
            StepCalls++;
            return true;
        }
    }

    /// <summary>Runs a causal PLE tile and advances the host history for snapshots and rollback.</summary>
    public bool TryBatch(ReadOnlySpan<float> keys, Span<float> residual, ReadOnlySpan<float> values,
        ReadOnlySpan<float> normKey, ReadOnlySpan<float> normQuery, ReadOnlySpan<float> normConv,
        Span<float> history, ReadOnlySpan<float> conv, int width, int hc, int kernel, int dilation, int slots, float eps, int tokens)
    {
        if (width < 1 || hc < 1 || kernel < 1 || dilation < 1 || tokens is < 1 or > 16
            || slots < checked((kernel - 1) * dilation + 1)) return false;
        int full = checked(width * hc), batch = checked(full * tokens), hist = checked(full * slots);
        if (keys.Length < batch || residual.Length < batch || values.Length < checked(width * tokens)
            || normKey.Length < full || normQuery.Length < full || normConv.Length < full
            || history.Length < hist || conv.Length < checked(full * kernel)) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_norms.Length < 3 * full) _norms = new float[3 * full];
            if (_next.Length < batch) _next = new float[batch];
            normKey[..full].CopyTo(_norms); normQuery[..full].CopyTo(_norms.AsSpan(full));
            normConv[..full].CopyTo(_norms.AsSpan(2 * full));
            Tensor Upload(string name, ReadOnlySpan<float> data)
            {
                var tensor = Buffer(name, data.Length);
                gpu.UploadInto(tensor, data);
                return tensor;
            }
            var kt = Upload("batchKey", keys[..batch]); var rt = Upload("batchRes", residual[..batch]);
            var vt = Upload("batchValue", values[..(width * tokens)]);
            var nt = Upload("norm", _norms.AsSpan(0, 3 * full)); var ht = Upload("history", history[..hist]);
            var ct = Upload("conv", conv[..(full * kernel)]);
            var gt = Buffer("batchGated", batch); var next = Buffer("batchNext", batch);
            gpu.Qwen4PleBatch(kt, rt, vt, nt, ht, ct, gt, next, width, hc, kernel, dilation, slots, eps, tokens);
            gpu.Download(rt, residual[..batch]); gpu.Download(next, _next.AsSpan(0, batch));
            int retained = Math.Max(0, slots - tokens), fresh = Math.Min(slots, tokens);
            if (retained > 0) history.Slice(tokens * full, retained * full).CopyTo(history);
            _next.AsSpan((tokens - fresh) * full, fresh * full).CopyTo(history.Slice(retained * full));
            BatchCalls++;
            return true;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _projections.Dispose();
            foreach (var t in _buffers.Values) gpu.Free(t);
            _buffers.Clear();
        }
    }
}
