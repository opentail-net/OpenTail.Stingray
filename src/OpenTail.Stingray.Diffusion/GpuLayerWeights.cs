using System.Collections.Concurrent;
using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// The weights of an SD 1.5 or SDXL UNet, or of a picture converter, on a GPU, each uploaded the first time it is asked for. The file is read only for the upload, so no
/// unpacked copy stays in memory (10 GB for SDXL). Threads of <see cref="UploadsAhead"/> may ask for them before the network does.
/// </summary>
/// <param name="reader">Names below are without the reader's prefix.</param>
/// <param name="backend">Owns the uploaded tensors until <see cref="Dispose"/>.</param>
/// <param name="convAlwaysHalf">Convolution weights as FP16 on every backend, not only where it prefers FP16 products.</param>
internal sealed class GpuLayerWeights(CachedWeightReader reader, IComputeBackend backend, bool convAlwaysHalf) : IDisposable
{
    // Lazy: whoever comes first uploads, and anybody else waits for that one weight.
    private readonly ConcurrentDictionary<string, Lazy<CoreTensor>> _matrices = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, Lazy<CoreTensor>> _convs = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, Lazy<CoreTensor>> _vectors = new(StringComparer.Ordinal);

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
        string bias = $"{layer}.bias";
        return (w, reader.Contains(bias) ? Get(_vectors, bias, half: false) : Get(_vectors, bias, () => backend.Upload(new float[outCh], TensorShape.D1(outCh))));
    }

    private CoreTensor Get(ConcurrentDictionary<string, Lazy<CoreTensor>> cache, string name, bool half) => Get(cache, name, () => Upload(name, half));

    private CoreTensor Get(ConcurrentDictionary<string, Lazy<CoreTensor>> cache, string name, Func<CoreTensor> upload) =>
        cache.GetOrAdd(name, _ => new Lazy<CoreTensor>(() =>
        {
            // Where the backend allows it, also while a batch is being recorded: the network then need not wait for the weights of its later blocks.
            if (!backend.CanUploadBeside) return upload();
            CoreTensor? uploaded = null;
            backend.UploadBeside(() => uploaded = upload());
            return uploaded!;
        })).Value;

    private unsafe CoreTensor Upload(string name, bool half)
    {
        if (half && reader.TryGetHalf(name, out nint data, out long count))
        {
            // As the file holds them. The detour through 32 bits gives the same values.
            var stored = backend.UploadHalf(new ReadOnlySpan<Half>((void*)data, checked((int)count)), TensorShape.D1(count));
            MappedPages.Release((void*)data, count * sizeof(ushort));
            return stored;
        }
        var w = reader.GetOnce(name);
        var shape = TensorShape.D1(w.Length);
        return half ? QuantizedGpuUpload.UploadAsHalf(backend, w, shape) : backend.Upload(w, shape);
    }

    public void Dispose()
    {
        foreach (var cache in new[] { _matrices, _convs, _vectors })
        {
            Parallel.ForEach(cache.Values, weight => { if (weight.IsValueCreated) backend.Free(weight.Value); });
            cache.Clear();
        }
    }
}
