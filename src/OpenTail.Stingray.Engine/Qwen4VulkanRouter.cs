using System.Runtime.InteropServices;
using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Engine;

/// <summary>Qwen4 router projection, softmax and top-k selection on Vulkan.</summary>
internal sealed class Qwen4VulkanRouter(VulkanBackend gpu) : IDisposable
{
    private readonly Qwen4VulkanMixers _projections = new(gpu, 256L * 1024 * 1024, shareProjectionScratch: true, profileName: "router");
    private readonly Lock _gate = new();
    private Tensor? _logitsDevice, _indicesDevice, _weightsDevice;
    private float[] _logits = [];
    private bool _disposed;
    internal int Calls { get; private set; }

    private Tensor Ensure(ref Tensor? tensor, int size)
    {
        if (tensor != null && tensor.ElementCount >= size) return tensor;
        if (tensor != null) gpu.Free(tensor);
        return tensor = gpu.Allocate(TensorShape.D1(size), exact: true);
    }

    /// <summary>Routes precomputed logits, preserving stable expert-index ties.</summary>
    public void Route(ReadOnlySpan<float> logits, Span<int> indices, Span<float> weights, int experts, int topK, int tokens, float scale)
    {
        if (experts is < 1 or > 1024 || topK < 1 || topK > experts || tokens < 1
            || logits.Length < checked(experts * tokens) || indices.Length < checked(topK * tokens) || weights.Length < checked(topK * tokens))
            throw new ArgumentException("Invalid Qwen4 router shape.");
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var lt = Ensure(ref _logitsDevice, experts * tokens);
            var it = Ensure(ref _indicesDevice, topK * tokens);
            var wt = Ensure(ref _weightsDevice, topK * tokens);
            gpu.UploadInto(lt, logits[..(experts * tokens)]);
            gpu.Qwen4MoeRoute(lt, it, wt, experts, topK, tokens, scale);
            gpu.Download(it, MemoryMarshal.Cast<int, float>(indices[..(topK * tokens)]));
            gpu.Download(wt, weights[..(topK * tokens)]);
            Calls++;
        }
    }

    public bool TryRoute(Qwen4ExpTensorRef router, ReadOnlySpan<float> input, Span<float> logits,
        Span<int> indices, Span<float> weights, int experts, int topK, float scale)
    {
        if (experts is < 1 or > 1024 || topK < 1 || topK > experts || logits.Length < experts) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_projections.TryProject(router, input, logits[..experts])) return false;
            Route(logits, indices, weights, experts, topK, 1, scale);
            return true;
        }
    }

    public bool TryRouteBatch(Qwen4ExpTensorRef router, float[] input, int[] indices, float[] weights,
        int tokens, int cols, int experts, int topK, float scale)
    {
        if (tokens < 2 || experts is < 1 or > 1024 || topK < 1 || topK > experts) return false;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int size = checked(tokens * experts);
            if (_logits.Length < size) _logits = new float[size];
            if (!_projections.TryProjectBatch(router, input, _logits, tokens, cols, experts)) return false;
            Route(_logits, indices, weights, experts, topK, tokens, scale);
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
            foreach (var t in new[] { _logitsDevice, _indicesDevice, _weightsDevice }) if (t != null) gpu.Free(t);
            _logitsDevice = _indicesDevice = _weightsDevice = null;
            _logits = [];
        }
    }
}
