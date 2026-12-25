using OpenTail.Stingray.Core;
using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion;

/// <summary>
/// The blocks of <see cref="VaeDecoder"/> and <see cref="VaeEncoder"/> on a GPU, with their weights. Each block frees its input unless told to keep it, and inside
/// the batch: the next tensor of that size then takes over the memory (1 GB for a picture of 1024 x 1024). One convolution per batch, so that none keeps the
/// device busy for long.
/// </summary>
internal sealed class VaeGpuBlocks(IWeightLoader weights, IImageOpsBackend ops) : IDisposable
{
    private const int NormGroups = 32;

    private readonly GpuLayerWeights _weights = new(new CachedWeightReader(weights, ""), ops, convAlwaysHalf: false);

    /// <summary>The blocks, or null when the device lacks an operation.</summary>
    public static VaeGpuBlocks? On(IComputeBackend? device, IWeightLoader weights) =>
        device is IImageOpsBackend { HasGroupNorm: true } ops ? new VaeGpuBlocks(weights, ops) : null;

    /// <summary>Whether a tensor of so many channels and pixels fits into one buffer, four of them into the device's memory, and one dispatch covers its pixels.</summary>
    public bool HasRoom(int channels, long pixels) => HasRoom(ops, channels * pixels) && pixels <= 65535L * 64;

    /// <summary>Whether a tensor of so many numbers fits into one buffer, and four of them into the device's memory.</summary>
    public static bool HasRoom(IComputeBackend device, long numbers) => device is not Vulkan.VulkanBackend vulkan
        || (numbers <= int.MaxValue && numbers * sizeof(float) <= vulkan.MaxStorageBufferRange && (ulong)(4 * numbers * sizeof(float)) <= vulkan.VramBytes);

    /// <summary>Call the result with a stage's name when it ends: with <c>STINGRAY_PROFILE_VAE=1</c> it prints how long the stage took.</summary>
    public static Action<string> StageClock(string part)
    {
        if (Environment.GetEnvironmentVariable("STINGRAY_PROFILE_VAE") != "1") return _ => { };
        var clock = System.Diagnostics.Stopwatch.StartNew();
        return stage =>
        {
            Console.Error.WriteLine($"[{part}] {stage}: {clock.Elapsed.TotalSeconds:F2}s");
            clock.Restart();
        };
    }

    public CoreTensor Upload(ReadOnlySpan<float> values) => ops.Upload(values, TensorShape.D1(values.Length));

    /// <summary>Reads a tensor back, and frees it.</summary>
    public float[] Download(CoreTensor x)
    {
        var values = new float[x.ElementCount];
        ops.Download(x, values);
        ops.Free(x);
        return values;
    }

    public CoreTensor Conv(string layer, CoreTensor x, int inCh, int outCh, int h, int w, int kernel, bool keep = false)
    {
        var (weight, bias) = _weights.Conv(layer, outCh);
        ops.BeginBatch();
        var y = ops.Conv2dImplicitGemm(x, weight, bias, inCh, outCh, h, w, kernel);
        if (!keep) ops.Free(x);
        ops.EndBatch();
        return y;
    }

    /// <summary>The norm, SiLU, a 3x3 convolution, and <paramref name="add"/> on top, which is freed.</summary>
    public CoreTensor NormConv(string norm, string conv, CoreTensor x, int inCh, int outCh, int h, int w, bool keep = false, CoreTensor? add = null)
    {
        var (scale, shift) = _weights.Norm(norm);
        var (weight, bias) = _weights.Conv(conv, outCh);
        ops.BeginBatch();
        var normed = ops.GroupNormSilu(x, scale, shift, inCh, h * w, NormGroups);
        if (!keep) ops.Free(x);
        var y = ops.Conv2dImplicitGemm(normed, weight, bias, inCh, outCh, h, w, 3);
        ops.Free(normed);
        if (add is not null)
        {
            ops.AddInPlace(y, add);
            ops.Free(add);
        }
        ops.EndBatch();
        return y;
    }

    /// <summary>A residual block. Its 1x1 shortcut, where the channels change, is nin_shortcut (CompVis) or conv_shortcut (diffusers).</summary>
    public CoreTensor Residual(string prefix, CoreTensor x, int inCh, int outCh, int h, int w)
    {
        bool same = inCh == outCh;
        var shortcut = same ? x : Conv(ShortcutLayer(prefix), x, inCh, outCh, h, w, 1, keep: true);
        var y = NormConv($"{prefix}.norm1", $"{prefix}.conv1", x, inCh, outCh, h, w, keep: same);
        return NormConv($"{prefix}.norm2", $"{prefix}.conv2", y, outCh, outCh, h, w, add: shortcut);
    }

    /// <summary>Every pixel becomes four, equal ones or as <see cref="ExpandLayer"/> says, then a 3x3 convolution.</summary>
    public CoreTensor Double(string layer, CoreTensor x, int ch, int h, int w)
    {
        if (ExpandLayer(weights, layer) is { } expand) x = Conv(expand, x, ch, 4 * ch, h, w, 1);
        var (weight, bias) = _weights.Conv(layer, ch);
        ops.BeginBatch();
        var doubled = x.ElementCount == 4L * ch * h * w ? ops.PixelShuffleGpu(x, 4 * ch, h, w, 2) : ops.Upsample2xGpu(x, ch, h, w);
        ops.Free(x);
        var y = ops.Conv2dImplicitGemm(doubled, weight, bias, ch, ch, 2 * h, 2 * w, 3);
        ops.Free(doubled);
        ops.EndBatch();
        return y;
    }

    /// <summary>The 1x1 convolution that makes the four pixels before an upsampling layer's own convolution, as SeedVR2's converter has it, or null.</summary>
    public static string? ExpandLayer(IWeightLoader weights, string upsample)
    {
        string expand = upsample[..(upsample.LastIndexOf('.') + 1)] + "upscale_conv";
        return weights.Contains(expand + ".weight") ? expand : null;
    }

    /// <summary>The strided convolution that halves a picture.</summary>
    public CoreTensor Halve(string layer, CoreTensor x, int ch, int h, int w)
    {
        var (weight, bias) = _weights.Conv(layer, ch);
        ops.BeginBatch();
        var y = ops.Conv2dHalve(x, weight, bias, ch, ch, h, w);
        ops.Free(x);
        ops.EndBatch();
        return y;
    }

    /// <summary>Uploads the weights of a layer now, for a caller who wants them there before their use. A layer that the checkpoint does not have is skipped.</summary>
    public void PlaceConv(string layer)
    {
        if (weights.Contains($"{layer}.weight") && weights.Contains($"{layer}.bias")) _weights.Conv(layer, outCh: 0);   // the length matters only without a bias
    }

    /// <inheritdoc cref="PlaceConv"/>
    public void PlaceNorm(string layer) => _weights.Norm(layer);

    /// <inheritdoc cref="PlaceConv"/>
    public void PlaceResidual(string prefix)
    {
        for (int half = 1; half <= 2; half++)
        {
            PlaceNorm($"{prefix}.norm{half}");
            PlaceConv($"{prefix}.conv{half}");
        }
        PlaceConv(ShortcutLayer(prefix));
    }

    private string ShortcutLayer(string prefix) => weights.Contains($"{prefix}.nin_shortcut.weight") ? $"{prefix}.nin_shortcut" : $"{prefix}.conv_shortcut";

    public void Dispose() => _weights.Dispose();
}
