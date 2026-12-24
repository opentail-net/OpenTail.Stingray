using OpenTail.Stingray.Core;
using OpenTail.Stingray.Vulkan;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>The picture converters of the Stable Diffusion family give the same on the GPU as on the processor.</summary>
public sealed class VaeOnGpuTests : HeavyTestBase
{
    [Theory]
    [InlineData("first_stage_model.", true)]
    [InlineData("", false)]
    public void Encoder_ReadsAPictureAsTheProcessorDoes(string prefix, bool compVis)
    {
        using var weights = new RandomWeights(prefix, compVis);
        var rgb = Numbers(3 * 64 * 96, seed: 3, low: 0, high: 1);

        using var backend = new VulkanBackend();
        using var onProcessor = new VaeEncoder(weights);
        using var onGpu = new VaeEncoder(weights, backend);

        AssertClose(onProcessor.Encode(rgb, 64, 96, scaleOverride: 1f), onGpu.Encode(rgb, 64, 96, scaleOverride: 1f), 2e-3f);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Decoder_DrawsAPictureAsTheProcessorDoes(bool compVis)
    {
        using var weights = new RandomWeights("", compVis);
        var latent = Numbers(4 * 8 * 12, seed: 4, low: -1, high: 1);

        using var backend = new VulkanBackend();
        using var onProcessor = new VaeDecoder(weights, backend: null, ownsLoader: false);
        using var onGpu = new VaeDecoder(weights, backend, ownsLoader: false);

        AssertClose(onProcessor.Decode(latent, 8, 12, 1f, 0f), onGpu.Decode(latent, 8, 12, 1f, 0f), 2e-3f);
    }

    [Theory]
    [InlineData(4, 4, 6, 10)]
    [InlineData(128, 128, 64, 96)]   // the tile of 64
    public void Conv2dHalve_PadsAtTheEndOnly(int inCh, int outCh, int h, int w)
    {
        var x = Numbers(inCh * h * w, seed: 5, low: -1, high: 1);
        var weight = Numbers(outCh * inCh * 9, seed: 6, low: -0.1f, high: 0.1f);
        var bias = Numbers(outCh, seed: 7, low: -1, high: 1);
        var padded = new float[inCh * (h + 1) * (w + 1)];
        for (int c = 0; c < inCh; c++)
            for (int row = 0; row < h; row++)
                Array.Copy(x, (c * h + row) * w, padded, (c * (h + 1) + row) * (w + 1), w);
        var expected = DiffusionOps.Conv2D(padded, weight, bias, 1, inCh, h + 1, w + 1, outCh, 3, 3, stride: 2, padding: 0);

        using var backend = new VulkanBackend();
        var y = backend.Conv2dHalve(backend.Upload(x, TensorShape.D1(x.Length)), backend.Upload(weight, TensorShape.D1(weight.Length)),
            backend.Upload(bias, TensorShape.D1(outCh)), inCh, outCh, h, w);
        var actual = new float[y.ElementCount];
        backend.Download(y, actual);

        AssertClose(expected, actual, 1e-4f);
    }

    [Fact]
    public void FullPool_KeepsTheSizesInUse()
    {
        const long Big = 256L << 20, Small = 16L << 20;   // numbers of four bytes: 1 GB and 64 MB
        using var backend = new VulkanBackend();
        void UseAndFree(long numbers, int count)
        {
            backend.BeginBatch();
            var tensors = Enumerable.Range(0, count).Select(_ => backend.Allocate(TensorShape.D1(numbers))).ToList();
            foreach (var tensor in tensors) backend.Free(tensor);
            backend.EndBatch();
        }

        UseAndFree(Big, 2);     // fills the pool
        UseAndFree(Small, 2);   // takes the place of one of the big ones
        long held = backend.LiveDeviceLocalBytes;
        UseAndFree(Small, 2);

        Assert.InRange(held, 1L << 30, (1L << 30) + (256L << 20));
        Assert.Equal(held, backend.LiveDeviceLocalBytes);
    }

    private static float[] Numbers(int count, int seed, float low, float high)
    {
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = low + (high - low) * random.NextSingle();
        return values;
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        float largest = expected.Max(MathF.Abs), difference = 0;
        for (int i = 0; i < expected.Length; i++) difference = MathF.Max(difference, MathF.Abs(expected[i] - actual[i]));
        Assert.True(largest > 0 && expected.Distinct().Count() > Math.Min(100, expected.Length / 2), "the expected values say nothing");
        Assert.True(difference <= tolerance * MathF.Max(1, largest), $"largest difference {difference}, largest value {largest}");
    }

    /// <summary>A converter with random weights in the CompVis or the diffusers layout. Sizes follow from the names.</summary>
    private sealed class RandomWeights : IWeightLoader
    {
        private readonly Dictionary<string, float[]> _tensors = new(StringComparer.Ordinal);

        public RandomWeights(string prefix, bool compVis)
        {
            void Add(string layer, int inCh, int outCh, int kernel)
            {
                // Small enough that the values neither die out nor grow from layer to layer.
                float size = MathF.Sqrt(3f / (inCh * kernel * kernel));
                _tensors[$"{prefix}{layer}.weight"] = Numbers(outCh * inCh * kernel * kernel, _tensors.Count, -size, size);
                _tensors[$"{prefix}{layer}.bias"] = Numbers(outCh, _tensors.Count, -0.1f, 0.1f);
            }
            void Norm(string layer, int ch)
            {
                _tensors[$"{prefix}{layer}.weight"] = Numbers(ch, _tensors.Count, 0.8f, 1.2f);
                _tensors[$"{prefix}{layer}.bias"] = Numbers(ch, _tensors.Count, -0.1f, 0.1f);
            }
            void Block(string layer, int inCh, int outCh)
            {
                Norm($"{layer}.norm1", inCh);
                Add($"{layer}.conv1", inCh, outCh, 3);
                Norm($"{layer}.norm2", outCh);
                Add($"{layer}.conv2", outCh, outCh, 3);
                if (inCh != outCh) Add($"{layer}.{(compVis ? "nin_shortcut" : "conv_shortcut")}", inCh, outCh, 1);
            }
            void Middle(string part)
            {
                Block(compVis ? $"{part}.mid.block_1" : $"{part}.mid_block.resnets.0", 512, 512);
                Block(compVis ? $"{part}.mid.block_2" : $"{part}.mid_block.resnets.1", 512, 512);
                string attention = compVis ? $"{part}.mid.attn_1" : $"{part}.mid_block.attentions.0";
                Norm(attention + (compVis ? ".norm" : ".group_norm"), 512);
                foreach (string projection in compVis ? new[] { "q", "k", "v", "proj_out" } : ["to_q", "to_k", "to_v", "to_out.0"])
                    Add($"{attention}.{projection}", 512, 512, 1);
            }

            int[] channels = [128, 256, 512, 512];
            Add("encoder.conv_in", 3, 128, 3);
            Add("decoder.conv_in", 4, 512, 3);
            for (int level = 0; level < 4; level++)
            {
                string down = compVis ? $"encoder.down.{level}" : $"encoder.down_blocks.{level}", up = compVis ? $"decoder.up.{level}" : $"decoder.up_blocks.{3 - level}";
                string block = compVis ? "block" : "resnets";
                for (int r = 0; r < 2; r++) Block($"{down}.{block}.{r}", r == 0 ? channels[Math.Max(0, level - 1)] : channels[level], channels[level]);
                for (int r = 0; r < 3; r++) Block($"{up}.{block}.{r}", r == 0 ? channels[Math.Min(3, level + 1)] : channels[level], channels[level]);
                if (level < 3) Add(compVis ? $"{down}.downsample.conv" : $"{down}.downsamplers.0.conv", channels[level], channels[level], 3);
                if (level > 0) Add(compVis ? $"{up}.upsample.conv" : $"{up}.upsamplers.0.conv", channels[level], channels[level], 3);
            }
            Middle("encoder");
            Middle("decoder");
            Norm(compVis ? "encoder.norm_out" : "encoder.conv_norm_out", 512);
            Norm(compVis ? "decoder.norm_out" : "decoder.conv_norm_out", 128);
            Add("encoder.conv_out", 512, 8, 3);
            Add("decoder.conv_out", 128, 3, 3);
            Add("quant_conv", 8, 8, 1);
            Add("post_quant_conv", 4, 4, 1);
        }

        public bool Contains(string name) => _tensors.ContainsKey(name);
        public float[] ReadF32(string name) => _tensors[name];
        public bool TryGetRaw(string name, out nint data, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (data, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }
        public void Dispose() { }
    }
}
