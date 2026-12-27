using CoreTensor = OpenTail.Stingray.Core.Tensor;

namespace OpenTail.Stingray.Diffusion.Wan;

/// <summary>
/// The Wan family's converter from a latent to one picture, on the graphics device: Wan 2.1, Qwen-Image and Krea-2 (<see cref="WanVaeDecoder3D"/>) and
/// Qwen-Image 2.1 (<see cref="QwenImage21.QwenImage21VaeDecoder"/>). They differ in their sizes, their tensor names and the shortcut of the up stages.
/// The one attention stays on the processor: it takes about a tenth of a second there.
/// </summary>
internal static class WanConverterOnDevice
{
    /// <summary>Residual blocks, and after them a doubling of the picture's size unless <paramref name="Resample"/> is null.</summary>
    /// <param name="ShortcutFrames">0: the up stage has no shortcut around it; else the frames over which it deals out the channels.</param>
    /// <param name="TimeConv">In a clip, the convolution that makes two pictures of each before the doubling of the size. <see cref="WanClipDecoder{T}"/> uses it.</param>
    internal readonly record struct Stage(string[] Blocks, int InChannels, int Channels, string? Resample, int ResampledChannels, int ShortcutFrames, string? TimeConv = null);

    /// <summary>Reads a tensor of the given length; for a 3D convolution the weights that a single frame uses.</summary>
    internal delegate float[] ReadWeight(string name, int length);

    private const float Eps = 1e-12f;

    // A step's weights by name, uploaded while the device computes the steps before it.
    private readonly record struct Step(string Prefix, (string Name, int Length, bool Matrix)[] Weights);

    /// <summary>Whether the device has the operations, and room for a picture from a latent of h x w: its largest tensor in one buffer, and four of that size in all.</summary>
    /// <param name="times">How many pictures a convolution reads together.</param>
    public static bool RunsOn(IComputeBackend? device, Stage[] stages, int h, int w, int times = 1)
    {
        if (device is not IImageOpsBackend { HasChannelNorm: true }) return false;
        long largest = 0, places = (long)h * w;
        foreach (var stage in stages)
        {
            largest = Math.Max(largest, Math.Max(stage.InChannels, stage.Channels) * places);
            if (stage.Resample is null) continue;
            places *= 4;
            largest = Math.Max(largest, Math.Max(stage.Channels, stage.ResampledChannels) * places);
        }
        return VaeGpuBlocks.HasRoom(device, times * largest);
    }

    /// <summary>A latent [latentChannels, h, w] to the network's output [outChannels, H, W], before clamping.</summary>
    public static float[] Decode(IComputeBackend device, ReadWeight read, float[] latent, int latentChannels, int firstChannels, Stage[] stages, int outChannels, int h, int w)
    {
        var ops = (IImageOpsBackend)device;
        var steps = Plan(latentChannels, firstChannels, stages, outChannels);
        using var layers = new DeviceLayers<Dictionary<string, CoreTensor>>(device, steps.Count, i => Upload(device, read, steps[i]), weights =>
        {
            foreach (var weight in weights.Values) device.Free(weight);
        });
        int at = 0;
        var run = new Run(ops);

        var x = device.Upload(latent, TensorShape.D1(latent.Length), exact: true);
        run.Use(layers[at++]);
        x = run.Conv(x, "conv2", latentChannels, latentChannels, h, w, 1);
        x = run.Conv(x, "decoder.conv1", latentChannels, firstChannels, h, w, 3);
        run.Use(layers[at++]);
        x = run.Residual(x, "decoder.middle.0", firstChannels, firstChannels, h, w);
        run.Use(layers[at++]);
        x = run.Attention(x, "decoder.middle.1", firstChannels, h, w);
        run.Use(layers[at++]);
        x = run.Residual(x, "decoder.middle.2", firstChannels, firstChannels, h, w);

        int channels = firstChannels;
        foreach (var stage in stages)
        {
            CoreTensor? input = null;
            for (int block = 0; block < stage.Blocks.Length; block++)
            {
                run.Use(layers[at++]);
                bool keep = block == 0 && stage.ShortcutFrames > 0;
                if (keep) input = x;
                x = run.Residual(x, stage.Blocks[block], block == 0 ? stage.InChannels : stage.Channels, stage.Channels, h, w, keep);
            }
            channels = stage.Channels;
            if (stage.Resample is null) continue;

            run.Use(layers[at++]);
            x = run.Upsample(x, stage, input, h, w);
            channels = stage.ResampledChannels;
            h *= 2;
            w *= 2;
        }

        run.Use(layers[at]);
        x = run.NormConv(x, "decoder.head.0", "decoder.head.2", channels, outChannels, h, w, 3);
        var picture = new float[outChannels * h * w];
        device.Download(x, picture);
        device.Free(x);
        return picture;
    }

    private static List<Step> Plan(int latentChannels, int firstChannels, Stage[] stages, int outChannels)
    {
        static (string, int, bool)[] Conv(string prefix, int inCh, int outCh, int kernel) =>
            [(prefix + ".weight", outCh * inCh * kernel * kernel, true), (prefix + ".bias", outCh, false)];
        static Step Block(string prefix, int inCh, int outCh) => new(prefix,
        [
            (prefix + ".residual.0.gamma", inCh, false), .. Conv(prefix + ".residual.2", inCh, outCh, 3),
            (prefix + ".residual.3.gamma", outCh, false), .. Conv(prefix + ".residual.6", outCh, outCh, 3),
            .. inCh == outCh ? [] : Conv(prefix + ".shortcut", inCh, outCh, 1),
        ]);

        List<Step> steps =
        [
            new("start", [.. Conv("conv2", latentChannels, latentChannels, 1), .. Conv("decoder.conv1", latentChannels, firstChannels, 3)]),
            Block("decoder.middle.0", firstChannels, firstChannels),
            new("decoder.middle.1",
            [
                ("decoder.middle.1.norm.gamma", firstChannels, false), .. Conv("decoder.middle.1.to_qkv", firstChannels, 3 * firstChannels, 1),
                .. Conv("decoder.middle.1.proj", firstChannels, firstChannels, 1),
            ]),
            Block("decoder.middle.2", firstChannels, firstChannels),
        ];
        int channels = firstChannels;
        foreach (var stage in stages)
        {
            for (int block = 0; block < stage.Blocks.Length; block++)
                steps.Add(Block(stage.Blocks[block], block == 0 ? stage.InChannels : stage.Channels, stage.Channels));
            channels = stage.Channels;
            if (stage.Resample is null) continue;
            steps.Add(new(stage.Resample, Conv(stage.Resample, stage.Channels, stage.ResampledChannels, 3)));
            channels = stage.ResampledChannels;
        }
        steps.Add(new("decoder.head", [("decoder.head.0.gamma", channels, false), .. Conv("decoder.head.2", channels, outChannels, 3)]));
        return steps;
    }

    private static Dictionary<string, CoreTensor> Upload(IComputeBackend device, ReadWeight read, Step step)
    {
        var tensors = new Dictionary<string, CoreTensor>(StringComparer.Ordinal);
        foreach (var (name, length, matrix) in step.Weights)
        {
            var values = read(name, length);
            tensors[name] = matrix && device.BestSgemmPrecision == SgemmPrecision.Fp16
                ? QuantizedGpuUpload.UploadAsHalf(device, values, TensorShape.D1(length))
                : device.Upload(values, TensorShape.D1(length), exact: true);
        }
        return tensors;
    }

    /// <summary>The operations, with the weights of the step at hand. Each frees its input unless told to keep it, and inside the batch: then the next tensor of
    /// that size takes over the memory. One convolution per batch, so that none keeps the device busy for long.</summary>
    private sealed class Run(IImageOpsBackend ops)
    {
        private Dictionary<string, CoreTensor> _weights = [];

        public void Use(Dictionary<string, CoreTensor> weights) => _weights = weights;

        private CoreTensor Convolve(CoreTensor x, string prefix, int inCh, int outCh, int h, int w, int kernel) =>
            ops.Conv2dImplicitGemm(x, _weights[prefix + ".weight"], _weights[prefix + ".bias"], inCh, outCh, h, w, kernel);

        public CoreTensor Conv(CoreTensor x, string prefix, int inCh, int outCh, int h, int w, int kernel, bool keep = false)
        {
            ops.BeginBatch();
            var y = Convolve(x, prefix, inCh, outCh, h, w, kernel);
            if (!keep) ops.Free(x);
            ops.EndBatch();
            return y;
        }

        /// <summary>The norm, SiLU if asked, then a convolution, and <paramref name="add"/> on top.</summary>
        public CoreTensor NormConv(CoreTensor x, string norm, string conv, int inCh, int outCh, int h, int w, int kernel, bool silu = true, bool keep = false, CoreTensor? add = null, bool keepAdd = false)
        {
            ops.BeginBatch();
            var normed = keep ? ops.Allocate(TensorShape.D1(inCh * h * w)) : x;
            ops.ChannelRmsNorm(normed, x, _weights[norm + ".gamma"], inCh, h * w, Eps, silu);
            var y = Convolve(normed, conv, inCh, outCh, h, w, kernel);
            ops.Free(normed);
            if (add is not null)
            {
                ops.AddInPlace(y, add);
                if (!keepAdd) ops.Free(add);
            }
            ops.EndBatch();
            return y;
        }

        public CoreTensor Residual(CoreTensor x, string prefix, int inCh, int outCh, int h, int w, bool keep = false)
        {
            bool same = inCh == outCh;
            var shortcut = same ? x : Conv(x, prefix + ".shortcut", inCh, outCh, h, w, 1, keep: true);
            var y = NormConv(x, prefix + ".residual.0", prefix + ".residual.2", inCh, outCh, h, w, 3, keep: same || keep);
            return NormConv(y, prefix + ".residual.3", prefix + ".residual.6", outCh, outCh, h, w, 3, add: shortcut, keepAdd: same && keep);
        }

        public CoreTensor Attention(CoreTensor x, string prefix, int channels, int h, int w)
        {
            var qkv = NormConv(x, prefix + ".norm", prefix + ".to_qkv", channels, 3 * channels, h, w, 1, silu: false, keep: true);
            var rows = new float[3 * channels * h * w];
            ops.Download(qkv, rows);
            ops.Free(qkv);
            var attended = WanVaeDecoder3D.AttendPositions(rows, channels, h * w);
            var y = Conv(ops.Upload(attended, TensorShape.D1(attended.Length), exact: true), prefix + ".proj", channels, channels, h, w, 1);
            ops.AddInPlace(y, x);
            ops.Free(x);
            return y;
        }

        /// <summary>Every place becomes four, then a 3x3 convolution, and the shortcut around both if there is one.</summary>
        public CoreTensor Upsample(CoreTensor x, Stage stage, CoreTensor? shortcut, int h, int w)
        {
            ops.BeginBatch();
            var doubled = ops.Upsample2xGpu(x, stage.Channels, h, w);
            ops.Free(x);
            var y = Convolve(doubled, stage.Resample!, stage.Channels, stage.ResampledChannels, 2 * h, 2 * w, 3);
            ops.Free(doubled);
            if (shortcut is not null)
            {
                ops.AddUpsampledShortcut(y, shortcut, stage.InChannels, stage.ResampledChannels, stage.ShortcutFrames, h, w);
                ops.Free(shortcut);
            }
            ops.EndBatch();
            return y;
        }
    }
}
