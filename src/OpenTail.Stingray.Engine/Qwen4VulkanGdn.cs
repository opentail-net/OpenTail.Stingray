using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Vulkan GDN scan with host-visible sequence state for Qwen4.</summary>
internal sealed class Qwen4VulkanGdn(VulkanBackend gpu) : IDisposable
{
    private readonly Dictionary<string, Tensor> _buffers = [];
    private readonly Lock _gate = new();
    private bool _disposed;
    internal int ScanCalls { get; private set; }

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

    public bool TryScan(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        ReadOnlySpan<float> alpha, ReadOnlySpan<float> beta, ReadOnlySpan<float> a,
        ReadOnlySpan<float> dt, ReadOnlySpan<float> norm, ReadOnlySpan<float> z,
        Span<float> state, Span<float> output, int tokens, int heads, int dim, float eps)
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
            var st = Upload("state", state[..(width * dim)]);
            var qt = Upload("q", q[..size]); var kt = Upload("k", k[..size]); var vt = Upload("v", v[..size]);
            var at = Upload("alpha", alpha[..gates]); var bt = Upload("beta", beta[..gates]);
            var aa = Upload("a", a[..heads]); var dd = Upload("dt", dt[..heads]); var nw = Upload("norm", norm[..dim]);
            var zz = Upload("z", z[..size]); var dst = Buffer("output", size);
            gpu.GdnRecurrenceScan(st, qt, kt, vt, at, bt, aa, dd, nw, zz, dst,
                heads, dim, eps, width, width, width, 0, width, width, tokens, sigmoidGate: true);
            gpu.Download(dst, output[..size]);
            gpu.Download(st, state[..(width * dim)]);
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
        }
    }
}
