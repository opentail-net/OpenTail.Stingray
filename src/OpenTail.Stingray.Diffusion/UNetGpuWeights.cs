using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// The weights of an SD 1.5 or SDXL UNet on a GPU, each uploaded the first time it is asked for. The file is read only for the upload, so no
/// unpacked copy stays in memory (10 GB for SDXL).
/// </summary>
/// <param name="reader">Names below are without the reader's prefix.</param>
/// <param name="backend">Owns the uploaded tensors until <see cref="Dispose"/>.</param>
/// <param name="convAlwaysHalf">Convolution weights as FP16 on every backend, not only where it prefers FP16 products.</param>
internal sealed class UNetGpuWeights(CachedWeightReader reader, IComputeBackend backend, bool convAlwaysHalf) : IDisposable
{
    private readonly Dictionary<string, CoreTensor> _matrices = new(StringComparer.Ordinal);
    private readonly Dictionary<string, CoreTensor> _convs = new(StringComparer.Ordinal);
    private readonly Dictionary<string, CoreTensor> _vectors = new(StringComparer.Ordinal);

    /// <summary>A layer's weight for a matrix product. FP16 where the backend prefers it: its product of FP32 activations with FP16 weights
    /// is chosen by the weight's type.</summary>
    public CoreTensor Matrix(string layer) => Get(_matrices, $"{layer}.weight", backend.BestSgemmPrecision == SgemmPrecision.Fp16);

    /// <summary>A layer's bias, or null when it has none.</summary>
    public CoreTensor? Bias(string layer) => _vectors.ContainsKey($"{layer}.bias") || reader.Contains($"{layer}.bias") ? Get(_vectors, $"{layer}.bias", half: false) : null;

    /// <summary>A norm layer's weight and bias.</summary>
    public (CoreTensor W, CoreTensor B) Norm(string layer) => (Get(_vectors, $"{layer}.weight", half: false), Get(_vectors, $"{layer}.bias", half: false));

    /// <summary>Weight and bias for <see cref="IImageOpsBackend.Conv2dImplicitGemm"/>. Its shader always reads a bias, so a layer without one
    /// gets zeros.</summary>
    public (CoreTensor W, CoreTensor B) Conv(string layer, int outCh)
    {
        var w = Get(_convs, $"{layer}.weight", convAlwaysHalf || backend.BestSgemmPrecision == SgemmPrecision.Fp16);
        if (Bias(layer) is not { } b)
            _vectors[$"{layer}.bias"] = b = backend.Upload(new float[outCh], TensorShape.D1(outCh));
        return (w, b);
    }

    private unsafe CoreTensor Get(Dictionary<string, CoreTensor> cache, string name, bool half)
    {
        if (cache.TryGetValue(name, out var gpu)) return gpu;
        if (half && reader.TryGetHalf(name, out nint data, out long count))
        {
            // As the file holds them. The detour through 32 bits gives the same values.
            gpu = backend.UploadHalf(new ReadOnlySpan<Half>((void*)data, checked((int)count)), TensorShape.D1(count));
            MappedPages.Release((void*)data, count * sizeof(ushort));
            return cache[name] = gpu;
        }
        var w = reader.GetOnce(name);
        var shape = TensorShape.D1(w.Length);
        return cache[name] = half ? QuantizedGpuUpload.UploadAsHalf(backend, w, shape) : backend.Upload(w, shape);
    }

    public void Dispose()
    {
        foreach (var cache in new[] { _matrices, _convs, _vectors })
        {
            foreach (var t in cache.Values) backend.Free(t);
            cache.Clear();
        }
    }
}
