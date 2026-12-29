using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Runs QSA attention over the selected cache rows using the Vulkan attention kernel.</summary>
internal sealed class Qwen4VulkanQsa(VulkanBackend gpu) : IDisposable
{
    private Tensor? _q, _k, _v, _out;
    private float[] _keys = [], _values = [];
    private readonly Lock _gate = new();
    private bool _disposed;
    internal int Calls { get; private set; }

    public bool TryAttend(ReadOnlySpan<float> query, List<float[]> keys, List<float[]> values,
        bool[]? selected, int count, int heads, int kvHeads, int dim, Span<float> output)
    {
        if (dim < 1 || dim > 256 || heads < 1 || kvHeads < 1 || heads % kvHeads != 0 || count < 1
            || count > keys.Count || count > values.Count || (selected != null && selected.Length < count)) return false;
        int width = checked(heads * dim);
        if (query.Length < width || output.Length < width) return false;
        int picked = 0;
        for (int t = 0; t < count; t++) if (selected is null || selected[t]) picked++;
        // Bound the temporary expanded GQA cache. Long contexts retain the CPU implementation.
        if (picked == 0 || (long)picked * width > 16 * 1024 * 1024) return false;
        int size = checked(picked * width);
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
            int at = 0, group = heads / kvHeads;
            for (int t = 0; t < count; t++)
            {
                if (selected != null && !selected[t]) continue;
                for (int h = 0; h < heads; h++)
                {
                    int src = (h / group) * dim, dst = at * width + h * dim;
                    keys[t].AsSpan(src, dim).CopyTo(_keys.AsSpan(dst, dim));
                    values[t].AsSpan(src, dim).CopyTo(_values.AsSpan(dst, dim));
                }
                at++;
            }
            gpu.UploadInto(qt, query[..width]);
            gpu.UploadInto(kt, _keys.AsSpan(0, size)); gpu.UploadInto(vt, _values.AsSpan(0, size));
            gpu.MultiHeadAttention(ot, qt, kt, vt, 1, picked, heads, dim);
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
            foreach (var t in new[] { _q, _k, _v, _out }) if (t != null) gpu.Free(t);
            _q = _k = _v = _out = null;
            _keys = _values = [];
        }
    }
}
