using System.Numerics.Tensors;
using OpenTail.Stingray.Diffusion.QwenImage21;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// The converter's weights. A convolution over three pictures becomes one over their channels side by side, the oldest first: the file's [output, input, 3 times, places] is read
/// as [output, 3 times * input, places]. Where fewer pictures have been seen yet, the weights of the missing ones are left out.
/// </summary>
internal sealed class WanClipWeights(IWeightLoader? weights)
{
    public const int Times = 3;

    public float[] Read(string name, int length)
    {
        if (weights is null || !weights.Contains(name)) throw new InvalidOperationException($"Wan VAE tensor not found: '{name}' (expected {length} elements).");
        var data = weights.ReadF32(name);
        return data.Length == length ? data : throw new InvalidOperationException($"Wan VAE tensor '{name}' has {data.Length} elements, expected {length}.");
    }

    /// <summary>A tensor as a single picture uses it: of a 3x3x3 convolution only the last of the three times, as nothing came before.</summary>
    public static float[] ReadForOnePicture(IWeightLoader? weights, string name, int length)
    {
        if (weights is null || !weights.Contains(name)) throw new InvalidOperationException($"Converter tensor not found: '{name}' (expected {length} elements).");
        var data = weights.ReadF32(name);
        if (data.Length == length) return data;
        if (data.Length != Times * length || length % 9 != 0) throw new InvalidOperationException($"Converter tensor '{name}' has {data.Length} elements, expected {length} or {Times * length}.");
        var last = new float[length];
        for (int pair = 0; pair < length / 9; pair++) data.AsSpan((pair * Times + 2) * 9, 9).CopyTo(last.AsSpan(pair * 9));
        return last;
    }

    /// <summary>The weights for the last <paramref name="times"/> of the three pictures.</summary>
    /// <param name="places">9 for a 3x3x3 convolution, 1 for a 3x1x1 one.</param>
    public float[] OverTime(string name, int inCh, int outCh, int places, int times) => LastTimes(Turned(Read(name, outCh * inCh * Times * places), inCh, outCh, places), inCh, outCh, places, times);

    private static float[] Turned(float[] stored, int inCh, int outCh, int places)
    {
        var turned = new float[stored.Length];
        DiffusionParallel.For(0, outCh, o =>
        {
            int row = o * inCh * Times * places;
            for (int time = 0; time < Times; time++)
                for (int i = 0; i < inCh; i++)
                    stored.AsSpan(row + (i * Times + time) * places, places).CopyTo(turned.AsSpan(row + (time * inCh + i) * places));
        });
        return turned;
    }

    /// <summary>Of weights for three pictures those for the last ones.</summary>
    public static float[] LastTimes(float[] turned, int inCh, int outCh, int places, int times)
    {
        if (times == Times) return turned;
        int row = inCh * Times * places, part = inCh * times * places;
        var last = new float[outCh * part];
        for (int o = 0; o < outCh; o++) turned.AsSpan((o + 1) * row - part, part).CopyTo(last.AsSpan(o * part));
        return last;
    }
}

/// <summary>The converter's arithmetic on the processor.</summary>
/// <param name="keepWeights">Keep the weights in memory, for a clip. A single picture uses each once.</param>
internal sealed class WanClipLayersOnProcessor(IWeightLoader? weights, bool keepWeights) : IWanClipLayers<float[]>
{
    private const float Eps = 1e-12f;

    private readonly WanClipWeights _file = new(weights);
    private readonly Dictionary<string, float[]> _kept = new(StringComparer.Ordinal);

    public float[] Upload(float[] planes) => planes;

    public float[] Download(float[] x) => x;

    public void Free(float[] x) { }

    public float[] Norm(float[] x, string name, int channels, int places, bool silu, bool keep = false)
    {
        var y = WanVaeDecoder3D.ChannelRmsNorm(x, Weight(name + ".gamma", channels), channels, 1, 1, places, Eps);
        if (silu) DiffusionOps.SiluInPlace(y);
        return y;
    }

    public float[] Conv(float[] x, string name, int inCh, int outCh, int h, int w, int kernel, bool keep = false) =>
        DiffusionOps.Conv2D(x, Weight(name + ".weight", outCh * inCh * kernel * kernel), Weight(name + ".bias", outCh), 1, inCh, h, w, outCh, kernel, kernel, 1, kernel / 2);

    public float[] ConvOverTime(float[]? older, float[]? newer, float[] x, string name, int inCh, int outCh, int h, int w) =>
        OverTime(older, newer, x, name, inCh, outCh, h, w, 3);

    /// <summary>A causal three-frame 1x1x1 convolution used to halve Wan VAE encoder time.</summary>
    public float[] TemporalConvOverTime(float[]? older, float[]? newer, float[] x, string name, int inCh, int outCh, int h, int w) =>
        OverTime(older, newer, x, name, inCh, outCh, h, w, 1);

    public (float[] First, float[] Second) Double(float[]? older, float[]? newer, float[] x, string name, int channels, int h, int w)
    {
        var both = OverTime(older, newer, x, name, channels, 2 * channels, h, w, 1);
        return (both[..(channels * h * w)], both[(channels * h * w)..]);
    }

    private float[] OverTime(float[]? older, float[]? newer, float[] x, string name, int inCh, int outCh, int h, int w, int kernel)
    {
        int times = older is not null ? 3 : newer is not null ? 2 : 1;
        var pictures = times switch { 1 => x, 2 => [.. newer!, .. x], _ => Join(older!, newer!, x) };
        return DiffusionOps.Conv2D(pictures, TimeWeights(name + ".weight", inCh, outCh, kernel * kernel, times), Weight(name + ".bias", outCh),
            1, times * inCh, h, w, outCh, kernel, kernel, 1, kernel / 2);
    }

    private static float[] Join(float[] a, float[] b, float[] c)
    {
        var all = new float[a.Length + b.Length + c.Length];
        a.CopyTo(all, 0);
        b.CopyTo(all, a.Length);
        c.CopyTo(all, a.Length + b.Length);
        return all;
    }

    public float[] Attend(float[] qkv, int channels, int places) => WanVaeDecoder3D.AttendPositions(qkv, channels, places);

    public float[] Upsample(float[] x, int channels, int h, int w) => DiffusionOps.Upsample2x(x, 1, channels, h, w);

    public void Add(float[] to, float[] x) => TensorPrimitives.Add(to, x, to);

    public void AddShortcut(float[] picture, float[] input, int inCh, int outCh, int frames, int h, int w) =>
        Add(picture, QwenImage21VaeDecoder.Shortcut(input, inCh, outCh, frames, h, w));

    private float[] Weight(string name, int length)
    {
        if (_kept.TryGetValue(name, out var kept)) return kept;
        var read = _file.Read(name, length);
        if (keepWeights) _kept[name] = read;
        return read;
    }

    // Kept for three pictures only: the shorter ones serve the first pictures of a clip.
    private float[] TimeWeights(string name, int inCh, int outCh, int places, int times)
    {
        if (!keepWeights) return _file.OverTime(name, inCh, outCh, places, times);
        if (!_kept.TryGetValue(name, out var all)) _kept[name] = all = _file.OverTime(name, inCh, outCh, places, WanClipWeights.Times);
        return WanClipWeights.LastTimes(all, inCh, outCh, places, times);
    }

    public void Dispose() => _kept.Clear();
}

/// <summary>The converter's arithmetic on a graphics device. The weights stay there, in half precision where the device multiplies that fastest; the one attention runs on the processor.</summary>
internal sealed class WanClipLayersOnDevice(IWeightLoader? weights, IImageOpsBackend device) : IWanClipLayers<CoreTensor>
{
    private const float Eps = 1e-12f;

    private readonly WanClipWeights _file = new(weights);
    private readonly Dictionary<string, CoreTensor> _uploaded = new(StringComparer.Ordinal);

    public CoreTensor Upload(float[] planes) => device.Upload(planes, TensorShape.D1(planes.Length), exact: true);

    public float[] Download(CoreTensor x)
    {
        var planes = new float[x.ElementCount];
        device.Download(x, planes);
        device.Free(x);
        return planes;
    }

    public void Free(CoreTensor x) => device.Free(x);

    public CoreTensor Norm(CoreTensor x, string name, int channels, int places, bool silu, bool keep = false)
    {
        var gamma = Vector(name + ".gamma", channels);
        var y = keep ? device.Allocate(TensorShape.D1(channels * places)) : x;
        device.ChannelRmsNorm(y, x, gamma, channels, places, Eps, silu);
        return y;
    }

    public CoreTensor Conv(CoreTensor x, string name, int inCh, int outCh, int h, int w, int kernel, bool keep = false)
    {
        var weight = Matrix(name + ".weight", () => _file.Read(name + ".weight", outCh * inCh * kernel * kernel));
        var bias = Vector(name + ".bias", outCh);
        var y = kernel == 3 ? device.Conv3x3Quick(x, weight, bias, inCh, outCh, h, w) : device.Conv2dImplicitGemm(x, weight, bias, inCh, outCh, h, w, kernel);
        if (!keep) device.Free(x);
        return y;
    }

    public CoreTensor ConvOverTime(CoreTensor? older, CoreTensor? newer, CoreTensor x, string name, int inCh, int outCh, int h, int w)
    {
        var weight = Matrix(name + ".weight", () => _file.OverTime(name + ".weight", inCh, outCh, 9, WanClipWeights.Times));
        var bias = Vector(name + ".bias", outCh);
        var empty = older is null ? Upload(new float[inCh * h * w]) : null;
        device.BeginBatch();
        var y = device.Conv3x3OverTime(older ?? empty!, newer ?? empty!, x, weight, bias, inCh, outCh, h, w);
        device.EndBatch();
        if (empty is not null) device.Free(empty);
        return y;
    }

    public (CoreTensor First, CoreTensor Second) Double(CoreTensor? older, CoreTensor? newer, CoreTensor x, string name, int channels, int h, int w)
    {
        int half = 3 * channels * channels;
        CoreTensor Weight(int part) => Matrix($"{name}.weight#{part}", () => _file.OverTime(name + ".weight", channels, 2 * channels, 1, WanClipWeights.Times).AsSpan(part * half, half).ToArray());
        CoreTensor Bias(int part) => Vector($"{name}.bias#{part}", channels, () => _file.Read(name + ".bias", 2 * channels).AsSpan(part * channels, channels).ToArray());
        CoreTensor[] weight = [Weight(0), Weight(1)], bias = [Bias(0), Bias(1)];
        var empty = older is null ? Upload(new float[channels * h * w]) : null;
        device.BeginBatch();
        var joined = device.JoinThree(older ?? empty!, newer ?? empty!, x, channels, h * w);
        var first = device.Conv2dImplicitGemm(joined, weight[0], bias[0], 3 * channels, channels, h, w, 1);
        var second = device.Conv2dImplicitGemm(joined, weight[1], bias[1], 3 * channels, channels, h, w, 1);
        device.Free(joined);
        device.EndBatch();
        if (empty is not null) device.Free(empty);
        return (first, second);
    }

    public CoreTensor Attend(CoreTensor qkv, int channels, int places) => Upload(WanVaeDecoder3D.AttendPositions(Download(qkv), channels, places));

    public CoreTensor Upsample(CoreTensor x, int channels, int h, int w)
    {
        var y = device.Upsample2xGpu(x, channels, h, w);
        device.Free(x);
        return y;
    }

    public void Add(CoreTensor to, CoreTensor x) => device.AddInPlace(to, x);

    public void AddShortcut(CoreTensor picture, CoreTensor input, int inCh, int outCh, int frames, int h, int w) =>
        device.AddUpsampledShortcut(picture, input, inCh, outCh, frames, h, w);

    private CoreTensor Vector(string name, int length, Func<float[]>? read = null)
    {
        if (!_uploaded.TryGetValue(name, out var there)) _uploaded[name] = there = Upload(read?.Invoke() ?? _file.Read(name, length));
        return there;
    }

    private CoreTensor Matrix(string name, Func<float[]> read)
    {
        if (_uploaded.TryGetValue(name, out var there)) return there;
        var values = read();
        return _uploaded[name] = device.BestSgemmPrecision == SgemmPrecision.Fp16 ? QuantizedGpuUpload.UploadAsHalf(device, values, TensorShape.D1(values.Length)) : Upload(values);
    }

    public void Dispose()
    {
        foreach (var tensor in _uploaded.Values) device.Free(tensor);
        _uploaded.Clear();
    }
}
