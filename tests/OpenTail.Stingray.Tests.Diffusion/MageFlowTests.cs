using OpenTail.Stingray.Core;
using OpenTail.Stingray.Diffusion;
using OpenTail.Stingray.Diffusion.MageFlow;
using OpenTail.Stingray.Diffusion.QwenImage;
using OpenTail.Stingray.Vulkan;
using Xunit;

namespace OpenTail.Stingray.Tests.Diffusion;

/// <summary>Mage-Flow without its files: noise levels, positions, time, the converter's block, and a small network on both devices.</summary>
public sealed class MageFlowTests
{
    private sealed class MadeUpWeights : IWeightLoader
    {
        public readonly Dictionary<string, float[]> Tensors = new(StringComparer.Ordinal);
        private readonly Random _random = new(5);

        public float[] Numbers(int length, float spread = 1f) => [.. Enumerable.Range(0, length).Select(_ => (float)(_random.NextDouble() * 2 - 1) * spread)];

        public void Layer(string name, int inputs, int outputs, float spread)
        {
            Tensors[name + ".weight"] = Numbers(inputs * outputs, spread);
            Tensors[name + ".bias"] = Numbers(outputs, 0.5f);
        }

        public bool Contains(string name) => Tensors.ContainsKey(name);
        public float[] ReadF32(string name) => (float[])Tensors[name].Clone();

        public bool TryGetRaw(string name, out nint dataPtr, out long byteLen, out DType dtype, out int rows, out int cols)
        {
            (dataPtr, byteLen, dtype, rows, cols) = (0, 0, default, 0, 0);
            return false;
        }

        public void Dispose() { }
    }

    /// <summary>Largest difference as a share of the largest number.</summary>
    private static double Apart(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        return expected.Zip(actual, (a, b) => Math.Abs((double)a - b)).Max() / expected.Max(v => Math.Abs((double)v));
    }

    [Fact]
    public void Sigmas_AreEvenAndShiftedBySix()
    {
        var levels = MageFlowPipeline.Schedule().Timesteps.ToArray();
        Assert.Equal(4, levels.Length);
        foreach (var (expected, actual) in new[] { 1f, 18f / 19, 6f / 7, 2f / 3 }.Zip(levels)) Assert.Equal(expected, actual, 6);
    }

    [Theory]
    [InlineData(1024, 768, true)]
    [InlineData(528, 512, true)]
    [InlineData(520, 512, false)]
    [InlineData(0, 512, false)]
    public void Size_IsAMultipleOfSixteen(int width, int height, bool fits) => Assert.Equal(fits, MageFlowPipeline.SizeError(width, height) is null);

    [Fact]
    public void Positions_LeaveThePromptAloneAndCentreEachPicture()
    {
        const int text = 2, dim = 128;
        var (cos, sin) = QwenImageRoPE.ComputeMageFlow(text, [(3, 4), (2, 1)]);
        Assert.Equal((text + 12 + 2) * dim, cos.Length);
        Assert.All(cos[..(text * dim)], v => Assert.Equal(1f, v));
        Assert.All(sin[..(text * dim)], v => Assert.Equal(0f, v));

        // The first wave of each axis turns by the position itself: numbers 0, 16 and 72 of a token.
        void At(int token, int picture, int row, int col)
        {
            foreach (var (place, position) in new[] { (0, picture), (16, row), (72, col) })
            {
                Assert.Equal(MathF.Cos(position), cos[token * dim + place], 5);
                Assert.Equal(MathF.Sin(position), sin[token * dim + place], 5);
            }
        }
        At(text, 0, -2, -2);           // three rows start at -2, where Qwen-Image's start at -1
        At(text + 11, 0, 0, 1);
        At(text + 12, 1, -1, -1);      // a given picture: number 1, centred on its own
        At(text + 13, 1, 0, -1);
    }

    [Theory]
    [InlineData(1f, 1f)]
    [InlineData(0.9473684f, 0.94921875f)]
    [InlineData(1.00390625f, 1f)]      // halfway between two: to the even one
    [InlineData(1.01171875f, 1.015625f)]
    [InlineData(-0.6666667f, -0.66796875f)]
    public void SixteenBits_AreTheNearest(float value, float expected) => Assert.Equal(expected, QwenImageModel.RoundToBf16(value));

    [Fact]
    public void Time_IsCosinesThenSinesOfRoundedNumbers()
    {
        var waves = QwenImageModel.MageFlowTimeWaves(1000f * 6f / 7f);
        Assert.Equal(256, waves.Length);
        float level = QwenImageModel.RoundToBf16(6f / 7f);
        Assert.Equal(QwenImageModel.RoundToBf16(MathF.Cos(level * 1000f)), waves[0]);
        Assert.Equal(QwenImageModel.RoundToBf16(MathF.Sin(level * QwenImageModel.RoundToBf16(0.01f) * 1000f)), waves[128 + 64]);
    }

    /// <summary>The converter's block against the same sums written out plainly.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Block_IsTheReferencesSums(bool timed)
    {
        const int width = 6, wide = 10, h = 3, w = 5;
        var file = new MadeUpWeights();
        file.Layer("b.conv1", width, width, 0.4f);
        file.Tensors["b.conv2.weight"] = file.Numbers(width * 9, 0.4f);
        file.Tensors["b.conv2.bias"] = file.Numbers(width, 0.4f);
        file.Layer("b.ca.1", width, width, 0.4f);
        file.Layer("b.conv3", width, width, 0.4f);
        file.Layer("b.conv4", width, wide, 0.4f);
        file.Layer("b.conv5", wide, width, 0.4f);
        float[]? time = timed ? file.Numbers(width) : null;
        float[][] parts = new float[6][];
        if (time is not null)
        {
            file.Layer("b.adaLN_modulation.1", width, 6 * width, 0.4f);
            var all = Product(time, "b.adaLN_modulation.1", 6 * width);
            for (int n = 0; n < 6; n++) parts[n] = all[(n * width)..((n + 1) * width)];
        }
        else
        {
            file.Layer("b.norm1", 1, width, 1f);
            file.Layer("b.norm2", 1, width, 1f);
            // shift, scale and strength, three of each half
            parts = [file.Tensors["b.norm1.bias"], [.. file.Tensors["b.norm1.weight"].Select(v => v - 1)], [1, 1, 1, 1, 1, 1],
                file.Tensors["b.norm2.bias"], [.. file.Tensors["b.norm2.weight"].Select(v => v - 1)], [1, 1, 1, 1, 1, 1]];
        }
        var x = file.Numbers(h * w * width);

        var expected = Plainly();
        new DiCoBlock(file, "b", width, time).Apply(x, h, w);
        Assert.True(Apart(expected, x) < 2e-5, $"{Apart(expected, x)}");

        float[] Product(float[] row, string name, int outputs) =>
            [.. Enumerable.Range(0, outputs).Select(o => file.Tensors[name + ".bias"][o] + row.Select((v, i) => v * file.Tensors[name + ".weight"][o * row.Length + i]).Sum())];

        float[] Normed(float[] row, float[] shift, float[] scale)
        {
            float mean = row.Average(), deviation = MathF.Sqrt(row.Select(v => (v - mean) * (v - mean)).Average() + 1e-6f);
            return [.. row.Select((v, i) => (v - mean) / deviation * (1 + scale[i]) + shift[i])];
        }

        float[] Plainly()
        {
            float[][] cells = [.. Enumerable.Range(0, h * w).Select(c => x[(c * width)..((c + 1) * width)])];
            var first = cells.Select(c => Product(Normed(c, parts[0], parts[1]), "b.conv1", width)).ToArray();
            var around = cells.Select((_, c) => Enumerable.Range(0, width).Select(ch =>
            {
                float sum = file.Tensors["b.conv2.bias"][ch];
                for (int k = 0; k < 9; k++)
                    if (c / w + k / 3 - 1 is >= 0 and < h and var row && c % w + k % 3 - 1 is >= 0 and < w and var col)
                        sum += first[row * w + col][ch] * file.Tensors["b.conv2.weight"][ch * 9 + k];
                return DiffusionOps.GeluExact(sum);
            }).ToArray()).ToArray();
            var by = Product([.. Enumerable.Range(0, width).Select(ch => around.Average(c => c[ch]))], "b.ca.1", width).Select(v => 1 / (1 + MathF.Exp(-v))).ToArray();
            return [.. cells.SelectMany((cell, c) =>
            {
                var half = Product([.. around[c].Select((v, ch) => v * by[ch])], "b.conv3", width).Select((v, ch) => cell[ch] + parts[2][ch] * v).ToArray();
                var up = Product(Normed(half, parts[3], parts[4]), "b.conv4", wide).Select(DiffusionOps.GeluExact).ToArray();
                return Product(up, "b.conv5", width).Select((v, ch) => half[ch] + parts[5][ch] * v);
            })];
        }
    }

    [Fact]
    public void ExactGelu_IsTheSameEightAtATime()
    {
        float[] x = [.. Enumerable.Range(-1000, 20011).Select(i => i / 150f)], y = [.. x];
        DiffusionOps.GeluExactInPlace(y);
        for (int i = 0; i < x.Length; i++) Assert.Equal(DiffusionOps.GeluExact(x[i]), y[i], 1e-5f + MathF.Abs(x[i]) * 1e-6f);
    }

    /// <summary>As stable-diffusion.cpp's resize_image_dims with the longest side at most 384 and cells of 32.</summary>
    [Theory]
    [InlineData(512, 512, 384, 384)]
    [InlineData(768, 512, 384, 256)]
    [InlineData(1024, 576, 384, 192)]   // 216, rounded down
    [InlineData(256, 272, 256, 288)]    // small enough: only rounded
    [InlineData(1024, 16, 384, 32)]
    public void SeenSize_IsTheReferences(int width, int height, int seenWidth, int seenHeight) =>
        Assert.Equal((seenWidth, seenHeight), MageFlowTextConditioning.SeenSize(width, height));

    [Fact]
    public void EditPrompt_NamesEachPictureAndDropsTheSystemTurn()
    {
        string text = MageFlowTextConditioning.RenderEdit("make it night", 2, 1);
        Assert.EndsWith("<|im_start|>user\nImage 1: <|vision_start|><|image_pad|><|image_pad|><|vision_end|>Image 2: <|vision_start|><|image_pad|><|vision_end|>make it night<|im_end|>\n<|im_start|>assistant\n", text);
        Assert.StartsWith(MageFlowTextConditioning.EditPrefix, text);

        // One token for each character, but for the prefix's 64.
        int[] Encode(string s) => s.StartsWith(MageFlowTextConditioning.EditPrefix, StringComparison.Ordinal)
            ? [.. Enumerable.Range(0, 64), .. s[MageFlowTextConditioning.EditPrefix.Length..].Select(c => (int)c)] : [.. s.Select(c => (int)c)];
        var (tokens, dropped) = MageFlowTextConditioning.Tokenize(Encode, "make it night", 2, 1);
        Assert.Equal(64, dropped);
        Assert.Equal('I', tokens[64]);
        Assert.Throws<InvalidOperationException>(() => MageFlowTextConditioning.Tokenize(s => [.. s.Select(c => (int)c)], "make it night", 2));
    }

    [Fact]
    public void ShrinkRgb_TakesTheMeanOfEachArea()
    {
        // Three columns to two: the middle one is shared.
        float[] picture = [0, 3, 6, 0, 3, 6, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1];
        var small = DiffusionOps.ShrinkRgb(picture, 3, 2, 2, 1);
        foreach (var (expected, actual) in new[] { 1f, 5f, 1f, 1f, 0.5f, 0.5f }.Zip(small)) Assert.Equal(expected, actual, 5);
        Assert.Same(picture, DiffusionOps.ShrinkRgb(picture, 3, 2, 3, 2));
    }

    private static readonly QwenImageParams Small = new(1, 8, 32, 2, true), SmallQwen = new(2, 4, 32, 2, false);

    private static MadeUpWeights SmallNetwork(QwenImageParams shape, int layers)
    {
        var file = new MadeUpWeights();
        int d = shape.HiddenDim;
        float even = 1f / MathF.Sqrt(d);
        file.Layer("img_in", shape.InChannels, d, 0.3f);
        file.Layer("txt_in", shape.ContextDim, d, 0.3f);
        file.Tensors["txt_norm.weight"] = file.Numbers(shape.ContextDim);
        file.Layer("time_text_embed.timestep_embedder.linear_1", 256, d, 0.1f);
        file.Layer("time_text_embed.timestep_embedder.linear_2", d, d, even);
        file.Layer("norm_out.linear", d, 2 * d, even);
        file.Layer("proj_out", d, shape.InChannels, even);
        for (int n = 0; n < layers; n++)
        {
            string p = $"transformer_blocks.{n}.";
            foreach (var name in new[] { "to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out" }) file.Layer(p + "attn." + name, d, d, even);
            foreach (var name in new[] { "norm_q", "norm_k", "norm_added_q", "norm_added_k" }) file.Tensors[$"{p}attn.{name}.weight"] = file.Numbers(128);
            foreach (var name in new[] { "img", "txt" })
            {
                file.Layer($"{p}{name}_mod.1", d, 6 * d, even);
                file.Layer($"{p}{name}_mlp.net.0.proj", d, 4 * d, even);
                file.Layer($"{p}{name}_mlp.net.2", 4 * d, d, even);
            }
        }
        return file;
    }

    /// <summary>The chip left out the biases of query, key and value until 2026-12-24.</summary>
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void Chip_DrawsWhatTheProcessorDraws(bool mage, bool withGiven)
    {
        VulkanBackend vulkan;
        try { vulkan = new VulkanBackend(); }
        catch (Exception e) { Assert.Skip($"no Vulkan device: {e.Message}"); return; }
        using var device = vulkan;
        var shape = mage ? Small : SmallQwen;
        using var file = SmallNetwork(shape, 2);
        const int h = 6, w = 10, text = 5;
        var latent = file.Numbers(shape.Channels * h * w);
        var prompt = file.Numbers(text * shape.ContextDim);
        QwenImageModel.GivenPicture[]? given = withGiven ? [new(file.Numbers(shape.Channels * 4 * 3), 4, 3)] : null;

        using var plain = new QwenImageModel(file, shape: shape);
        var expected = plain.Forward(latent, 700f, prompt, h, w, given: given);
        using var onChip = new QwenImageModel(file, backend: vulkan, shape: shape);
        bool ran = false;
        onChip.OnBlockOutputGpu = (_, _) => ran = true;
        var actual = onChip.Forward(latent, 700f, prompt, h, w, given: given);

        Assert.True(ran);
        Assert.Equal(latent.Length, actual.Length);
        Assert.True(Apart(expected, actual) < 5e-3, $"{Apart(expected, actual)}");
        if (withGiven) Assert.True(Apart(expected, plain.Forward(latent, 700f, prompt, h, w)) > 5e-3); // the given picture counts
    }
}
