using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.QwenImage21;
using OpenTail.Stingray.Diffusion.Wan;
using OpenTail.Stingray.Tests.Audio;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The picture converters of the Wan family (Krea-2, Qwen-Image, Qwen-Image 2.1) on the graphics device, against the processor.</summary>
public sealed class WanConverterOnDeviceTests
{
    internal static VulkanBackend Device()
    {
        try { return new VulkanBackend(); }
        catch (Exception ex) { Assert.Skip($"Vulkan device could not be created: {ex.Message}"); throw; }
    }

    internal static double RelativeError(float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        double squares = 0, errors = 0;
        for (int i = 0; i < want.Length; i++)
        {
            errors += Math.Pow((double)got[i] - want[i], 2);
            squares += (double)want[i] * want[i];
        }
        return Math.Sqrt(errors / squares);
    }

    internal static float[] Values(int count, int seed, float size = 1f)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * size)];
    }

    /// <summary>Weights that half precision holds exactly, as the device keeps them.</summary>
    internal sealed class Weights : IWeightLoader
    {
        private readonly Dictionary<string, float[]> _tensors = new(StringComparer.Ordinal);

        public void Add(string name, int length, float size) =>
            _tensors[name] = [.. Values(length, _tensors.Count, size).Select(v => (float)(Half)v)];

        /// <summary>Sized so that a layer's output is about as large as its input.</summary>
        public void Conv(string name, int inCh, int outCh, int places)
        {
            Add(name + ".weight", outCh * inCh * places, 1.7f / MathF.Sqrt(inCh * places));
            Add(name + ".bias", outCh, 0.1f);
        }

        /// <param name="places">Weights per pair of channels: 9 for a 3x3 convolution, 27 for a 3x3x3 one.</param>
        public void Block(string name, int inCh, int outCh, int places)
        {
            Add(name + ".residual.0.gamma", inCh, 1f);
            Conv(name + ".residual.2", inCh, outCh, places);
            Add(name + ".residual.3.gamma", outCh, 1f);
            Conv(name + ".residual.6", outCh, outCh, places);
            if (inCh != outCh) Conv(name + ".shortcut", inCh, outCh, 1);
        }

        public void Start(int latentChannels, int channels, int places)
        {
            Conv("conv2", latentChannels, latentChannels, 1);
            Conv("decoder.conv1", latentChannels, channels, places);
            Block("decoder.middle.0", channels, channels, places);
            Add("decoder.middle.1.norm.gamma", channels, 1f);
            Conv("decoder.middle.1.to_qkv", channels, 3 * channels, 1);
            Conv("decoder.middle.1.proj", channels, channels, 1);
            Block("decoder.middle.2", channels, channels, places);
        }

        public bool Contains(string name) => _tensors.ContainsKey(name);
        public float[] ReadF32(string name) => _tensors[name];

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }

        public void Dispose() { }
    }

    // 257 and 1100 places are more than one group of 256 threads, with a last one that is not full.
    [Theory]
    [InlineData(4, 1, false)]
    [InlineData(6, 257, true)]
    [InlineData(48, 1100, false)]
    [InlineData(48, 1100, true)]
    public void Norm_MatchesTheProcessor(int channels, int places, bool silu)
    {
        using var vk = Device();
        float[] x = Values(channels * places, 1, 30f), gamma = Values(channels, 2, 3f), got = new float[x.Length];
        var want = WanVaeDecoder3D.ChannelRmsNorm(x, gamma, channels, 1, 1, places, 1e-12f);
        if (silu) DiffusionOps.SiluInPlace(want);

        using Tensor gx = vk.Upload(x, TensorShape.D1(x.Length), exact: true), gg = vk.Upload(gamma, TensorShape.D1(channels), exact: true), output = vk.Allocate(TensorShape.D1(x.Length));
        vk.ChannelRmsNorm(output, gx, gg, channels, places, 1e-12f, silu);
        vk.Download(output, got);
        Assert.True(RelativeError(want, got) < 2e-6, "into another tensor");
        vk.Download(gx, got);
        Assert.Equal(x, got);

        vk.ChannelRmsNorm(gx, gx, gg, channels, places, 1e-12f, silu);
        vk.Download(gx, got);
        Assert.True(RelativeError(want, got) < 2e-6, "in place");
    }

    // The released decoder's three kinds of stage, an eighth or less of their size, and a picture larger than one group of threads.
    [Theory]
    [InlineData(8, 8, 2, 3, 5)]
    [InlineData(8, 4, 2, 2, 3)]
    [InlineData(8, 4, 1, 2, 3)]
    [InlineData(16, 8, 1, 17, 19)]
    public void Shortcut_MatchesTheProcessor(int inCh, int outCh, int frames, int h, int w)
    {
        using var vk = Device();
        float[] x = Values(inCh * h * w, 3), picture = Values(outCh * 4 * h * w, 4), got = new float[picture.Length];
        var shortcut = QwenImage21VaeDecoder.Shortcut(x, inCh, outCh, frames, h, w);
        float[] want = [.. picture.Zip(shortcut, (a, b) => a + b)];

        using Tensor gx = vk.Upload(x, TensorShape.D1(x.Length), exact: true), gp = vk.Upload(picture, TensorShape.D1(picture.Length), exact: true);
        vk.AddUpsampledShortcut(gp, gx, inCh, outCh, frames, h, w);
        vk.Download(gp, got);
        Assert.Equal(want, got);
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(6, 5)]
    public void QwenImage21Decoder_MatchesTheProcessor(int h, int w)
    {
        var p = new QwenImage21VaeParams { LatentChannels = 8, Dims = [32, 32, 32, 16, 8], TemporalUpsample = [true, true, false], ResBlocks = 2 };
        using var weights = new Weights();
        weights.Start(8, 32, 9);
        for (int stage = 0; stage < 4; stage++)
        {
            int inCh = p.Dims[stage], outCh = p.Dims[stage + 1];
            weights.Block($"decoder.upsamples.{stage}.upsamples.0", inCh, outCh, 9);
            weights.Block($"decoder.upsamples.{stage}.upsamples.1", outCh, outCh, 9);
            if (stage < 3) weights.Conv($"decoder.upsamples.{stage}.upsamples.2.resample.1", outCh, outCh, 9);
        }
        weights.Add("decoder.head.0.gamma", 8, 1f);
        weights.Conv("decoder.head.2", 8, 4, 9);
        var latent = Values(8 * h * w, 5);

        using var vk = Device();
        var want = new QwenImage21VaeDecoder(weights, p).DecodeRaw(latent, h, w);
        var got = new QwenImage21VaeDecoder(weights, p, vk).DecodeRaw(latent, h, w);

        Assert.Equal(4 * 64 * h * w, got.Length);
        double error = RelativeError(want, got);
        Assert.True(error < 1e-4, $"relative error {error:E2}");
    }

    /// <summary>The released model's sizes, with made-up weights: a 3x3x3 convolution must use the last of its three times.</summary>
    [Fact]
    public void WanDecoder_MatchesTheProcessor()
    {
        using var weights = new Weights();
        weights.Start(16, 384, 27);
        int[] inputs = [384, 192, 192, 96], outputs = [384, 384, 192, 96];
        int index = 0;
        for (int stage = 0; stage < 4; stage++)
        {
            for (int block = 0; block < 3; block++) weights.Block($"decoder.upsamples.{index++}", block == 0 ? inputs[stage] : outputs[stage], outputs[stage], 27);
            if (stage < 3) weights.Conv($"decoder.upsamples.{index++}.resample.1", outputs[stage], outputs[stage] / 2, 9);
        }
        weights.Add("decoder.head.0.gamma", 96, 1f);
        weights.Conv("decoder.head.2", 96, 3, 27);
        var latent = Values(16 * 3 * 4, 6);

        using var vk = Device();
        using var processor = new WanVaeDecoder3D(weights);
        using var device = new WanVaeDecoder3D(weights, vk);
        var want = processor.Decode(latent, 1, 3, 4)[0];
        var got = device.Decode(latent, 1, 3, 4)[0];

        Assert.True(want.Max() - want.Min() > 0.1f, "the made-up picture is flat");
        double error = RelativeError(want, got);
        Assert.True(error < 1e-4, $"relative error {error:E2}");
    }
}

/// <summary>The same on the real converters.</summary>
public sealed class WanConverterOnDeviceRealWeightsTests(ITestOutputHelper output) : HeavyTestBase
{
    private static string Require(string file)
    {
        string? path = AudioTestPaths.FindModelFile(file) ?? AudioTestPaths.FindModelFile($"diffusion/{file}");
        Assert.SkipUnless(path is not null, $"{file} not found in any _models folder");
        return path!;
    }

    private void Compare(string name, Func<IComputeBackend?, float[]> decode)
    {
        using var vk = WanConverterOnDeviceTests.Device();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var want = decode(null);
        double processor = sw.Elapsed.TotalSeconds;
        sw.Restart();
        var got = decode(vk);
        double device = sw.Elapsed.TotalSeconds;
        double largest = want.Zip(got, (a, b) => Math.Abs(a - b)).Max() * 255, average = want.Zip(got, (a, b) => Math.Abs((double)a - b)).Average() * 255;
        output.WriteLine($"{name}: processor {processor:F2} s, device {device:F2} s; difference {average:F4} of 255 on average, {largest:F3} at most");
        Assert.True(average < 0.05 && largest < 3, $"{name}: {average:F4} of 255 on average, {largest:F3} at most");
    }

    [Theory]
    [InlineData(512)]
    [InlineData(1024)]
    public void Krea2AndQwenImage(int size)
    {
        using var weights = SafetensorsLoader.Open(Require("qwen_image_vae.safetensors"));
        int side = size / 8;
        var latent = EulerFlowScheduler.SampleNoise(16 * side * side, 3);
        Compare($"Krea-2, {size}x{size}", device =>
        {
            using var vae = new WanVaeDecoder3D(weights, device);
            return vae.Decode(latent, 1, side, side)[0];
        });
    }

    [Theory]
    [InlineData(512)]
    [InlineData(1024)]
    public void QwenImage21(int size)
    {
        using var weights = SafetensorsLoader.Open(Require("qwen-image-2.1-aux/qwen_image_2.1_vae_bf16.safetensors"));
        int side = size / 16;
        var latent = EulerFlowScheduler.SampleNoise(64 * side * side, 3);
        Compare($"Qwen-Image 2.1, {size}x{size}", device => new QwenImage21VaeDecoder(weights, device: device).Decode(latent, side, side));
    }
}
